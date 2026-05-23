"""
USDT Checker (Multicall3) — fast multi-chain USDT balance checker.

Reads private keys from PKEVM.txt (one per line), derives addresses,
then queries USDT balance across 6 EVM chains using Multicall3 batching.
"""

import csv
import time
from concurrent.futures import ThreadPoolExecutor

from eth_account import Account
from web3 import Web3
from rich import box
from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table
from rich.text import Text

console = Console()

# ----- Config -----------------------------------------------------------------

# Per-chain config: list of RPCs (fallback in order), USDT contract, decimals,
# and batch size (smaller for stricter RPCs like ETH/Polygon publics).
CHAINS = {
    "ETH": {
        "rpcs": [
            "https://ethereum-rpc.publicnode.com",
            "https://rpc.ankr.com/eth",
            "https://eth.llamarpc.com",
            "https://cloudflare-eth.com",
        ],
        "usdt": "0xdAC17F958D2ee523a2206206994597C13D831ec7",
        "decimals": 6,
        "batch": 100,
    },
    "BSC": {
        "rpcs": [
            "https://bsc-dataseed.binance.org",
            "https://bsc-rpc.publicnode.com",
            "https://rpc.ankr.com/bsc",
        ],
        "usdt": "0x55d398326f99059fF775485246999027B3197955",
        "decimals": 18,
        "batch": 400,
    },
    "BASE": {
        "rpcs": [
            "https://mainnet.base.org",
            "https://base-rpc.publicnode.com",
            "https://base.llamarpc.com",
        ],
        "usdt": "0xfde4C96c8593536E31F229EA8f37b2ADa2699bb2",
        "decimals": 6,
        "batch": 400,
    },
    "ARB": {
        "rpcs": [
            "https://arb1.arbitrum.io/rpc",
            "https://arbitrum-one-rpc.publicnode.com",
            "https://rpc.ankr.com/arbitrum",
        ],
        "usdt": "0xFd086bC7CD5C481DCC9C85ebE478A1C0b69FCbb9",
        "decimals": 6,
        "batch": 400,
    },
    "OP": {
        "rpcs": [
            "https://mainnet.optimism.io",
            "https://optimism-rpc.publicnode.com",
            "https://rpc.ankr.com/optimism",
        ],
        "usdt": "0x94b008aA00579c1307B0EF2c499aD98a8ce58e58",
        "decimals": 6,
        "batch": 400,
    },
    "POLY": {
        "rpcs": [
            "https://polygon-rpc.com",
            "https://polygon-bor-rpc.publicnode.com",
            "https://rpc.ankr.com/polygon",
            "https://polygon.llamarpc.com",
        ],
        "usdt": "0xc2132D05D31c914a87C6611C10748AEb04B58e8F",
        "decimals": 6,
        "batch": 100,
    },
}

# Multicall3 deployed at the same address on every major EVM chain.
MULTICALL3 = "0xcA11bde05977b3631167028862bE2a173976CA11"

MULTICALL3_ABI = [{
    "inputs": [{
        "components": [
            {"name": "target",       "type": "address"},
            {"name": "allowFailure", "type": "bool"},
            {"name": "callData",     "type": "bytes"},
        ],
        "name": "calls",
        "type": "tuple[]",
    }],
    "name": "aggregate3",
    "outputs": [{
        "components": [
            {"name": "success",    "type": "bool"},
            {"name": "returnData", "type": "bytes"},
        ],
        "name": "returnData",
        "type": "tuple[]",
    }],
    "stateMutability": "payable",
    "type": "function",
}]

BATCH_SIZE = 400      # default; bisa di-override per-chain via cfg["batch"]
MAX_RETRIES = 3       # retry per RPC sebelum pindah ke RPC berikutnya
INPUT_FILE = "PKEVM.txt"
OUTPUT_CSV = "balances.csv"

# Pre-computed selector for balanceOf(address) — version-agnostic.
BALANCE_OF_SELECTOR = Web3.keccak(text="balanceOf(address)")[:4]


# ----- Helpers ----------------------------------------------------------------

def derive_address(pk: str):
    try:
        return Account.from_key(pk.strip()).address
    except Exception:
        return None


def encode_balance_of(address: str) -> bytes:
    """Manual ABI encoding so we don't depend on web3.py version quirks."""
    addr_bytes = bytes.fromhex(address[2:].lower().zfill(64))
    return BALANCE_OF_SELECTOR + addr_bytes


def _build_w3(rpc: str) -> Web3:
    return Web3(Web3.HTTPProvider(rpc, request_kwargs={"timeout": 30}))


def check_chain(name: str, cfg: dict, addresses: list, on_progress=None) -> tuple:
    """
    Return (balances, errors) where:
      - balances: list of float|None parallel to `addresses`
      - errors: list[str] of human-readable error messages (empty if all good)
    """
    rpcs = cfg["rpcs"]
    usdt_address = Web3.to_checksum_address(cfg["usdt"])
    decimals = cfg["decimals"]
    batch_size = cfg.get("batch", BATCH_SIZE)

    results = [None] * len(addresses)
    errors: list = []

    # Build calls only for valid addresses, remember original index
    calls = []
    indices = []
    for i, addr in enumerate(addresses):
        if not addr:
            continue
        try:
            checksum = Web3.to_checksum_address(addr)
            calls.append((usdt_address, True, encode_balance_of(checksum)))
            indices.append(i)
        except Exception:
            results[i] = None

    # Start with first RPC, rotate on persistent failure
    rpc_idx = 0
    w3 = _build_w3(rpcs[rpc_idx])
    multicall = w3.eth.contract(
        address=Web3.to_checksum_address(MULTICALL3),
        abi=MULTICALL3_ABI,
    )

    done = 0
    for start in range(0, len(calls), batch_size):
        batch = calls[start:start + batch_size]
        batch_idx = indices[start:start + batch_size]

        success = False
        last_err = None

        # Try each RPC, with MAX_RETRIES per RPC
        attempts_left = list(range(rpc_idx, len(rpcs)))
        for try_rpc_idx in attempts_left:
            if try_rpc_idx != rpc_idx:
                # switch to a new RPC
                rpc_idx = try_rpc_idx
                w3 = _build_w3(rpcs[rpc_idx])
                multicall = w3.eth.contract(
                    address=Web3.to_checksum_address(MULTICALL3),
                    abi=MULTICALL3_ABI,
                )

            for attempt in range(MAX_RETRIES):
                try:
                    ret = multicall.functions.aggregate3(batch).call()
                    for j, (call_ok, data) in enumerate(ret):
                        orig_i = batch_idx[j]
                        if call_ok and data:
                            try:
                                raw = int.from_bytes(data, "big")
                                results[orig_i] = raw / (10 ** decimals)
                            except Exception:
                                results[orig_i] = None
                        else:
                            results[orig_i] = 0.0
                    success = True
                    break
                except Exception as e:
                    last_err = e
                    time.sleep(1.0 * (attempt + 1))
            if success:
                break  # don't try next RPC

        if not success:
            errors.append(
                f"{name}: batch {start}-{start + len(batch)} failed on all "
                f"{len(rpcs)} RPCs (last error: {type(last_err).__name__}: {last_err})"
            )

        done += len(batch)
        if on_progress:
            on_progress(done)

    return results, errors


# ----- Output -----------------------------------------------------------------

def build_table(addresses, balances, only_nonzero=True) -> Table:
    table = Table(
        box=box.SIMPLE_HEAVY,
        show_header=True,
        header_style="bold cyan",
        border_style="bright_black",
        expand=True,
        pad_edge=False,
    )
    table.add_column("No",     style="dim",          width=5,  justify="right")
    table.add_column("Wallet", style="bright_white", width=44)
    for chain in CHAINS:
        table.add_column(chain, justify="right", width=12)

    for i, addr in enumerate(addresses):
        row_vals = [balances[c][i] for c in CHAINS]
        has_balance = any(v is not None and v > 0 for v in row_vals)
        if only_nonzero and not has_balance:
            continue

        short = f"{addr[:6]}...{addr[-4:]}" if addr else "INVALID"
        cells = [str(i + 1), short]
        for v in row_vals:
            if v is None:
                cells.append(Text("ERR", style="red"))
            elif v == 0:
                cells.append(Text("0", style="dim"))
            else:
                cells.append(Text(f"{v:,.2f}", style="bold green"))
        table.add_row(*cells)
    return table


def write_csv(path, addresses, balances):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "address"] + list(CHAINS.keys()) + ["total"])
        for i, addr in enumerate(addresses):
            row = [i + 1, addr or "INVALID"]
            total = 0.0
            for c in CHAINS:
                v = balances[c][i]
                if v is None:
                    row.append("ERR")
                else:
                    row.append(f"{v:.6f}")
                    total += v
            row.append(f"{total:.6f}")
            w.writerow(row)


# ----- Main -------------------------------------------------------------------

def main():
    with open(INPUT_FILE, "r") as f:
        pks = [line.strip() for line in f if line.strip()]

    console.print(
        f"\n[bold cyan]USDT Checker (Multicall3)[/bold cyan] — "
        f"[dim]{len(pks)} wallets[/dim] | chains: {', '.join(CHAINS.keys())}\n"
    )

    # Step 1: derive addresses (CPU-bound, run in threads)
    with console.status("[cyan]Deriving addresses..."):
        with ThreadPoolExecutor(max_workers=16) as ex:
            addresses = list(ex.map(derive_address, pks))
    valid = sum(1 for a in addresses if a)
    console.print(f"[green]✓[/green] {valid}/{len(pks)} valid addresses\n")

    # Step 2: query each chain in parallel (1 thread per chain)
    balances = {}
    all_errors: list = []
    with Progress(
        SpinnerColumn(),
        TextColumn("[bold]{task.description}"),
        BarColumn(bar_width=40),
        TextColumn("[cyan]{task.completed}/{task.total}[/cyan]"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        tasks = {
            name: progress.add_task(f"[cyan]{name:<5}[/cyan]", total=valid)
            for name in CHAINS
        }

        def run(name, cfg):
            res, errs = check_chain(
                name, cfg, addresses,
                on_progress=lambda d: progress.update(tasks[name], completed=d),
            )
            progress.update(tasks[name], completed=valid)
            return name, res, errs

        with ThreadPoolExecutor(max_workers=len(CHAINS)) as ex:
            futures = [ex.submit(run, n, c) for n, c in CHAINS.items()]
            for fut in futures:
                name, res, errs = fut.result()
                balances[name] = res
                all_errors.extend(errs)

    # Print errors after Progress closed (so they're not hidden)
    if all_errors:
        console.print()
        for err in all_errors:
            console.print(f"[red]✗ {err}[/red]")

    # Step 3: render
    console.print()
    nonzero_table = build_table(addresses, balances, only_nonzero=True)
    if nonzero_table.row_count == 0:
        console.print("[dim](no wallet has non-zero USDT on any chain)[/dim]")
    else:
        console.print("[bold cyan]Wallets with USDT:[/bold cyan]")
        console.print(nonzero_table)

    # Step 4: summary
    totals = {}
    for c in CHAINS:
        totals[c] = sum(v for v in balances[c] if v)
    grand = sum(totals.values())

    console.print("\n[bold cyan]Total per chain:[/bold cyan]")
    for c, t in totals.items():
        console.print(f"  [cyan]{c:<5}[/cyan]: [bold green]{t:>14,.2f}[/bold green] USDT")
    console.print(f"\n[bold green]GRAND TOTAL: {grand:,.2f} USDT[/bold green]")

    # Step 5: CSV
    write_csv(OUTPUT_CSV, addresses, balances)
    console.print(f"\n[dim]Full results saved to[/dim] [bold]{OUTPUT_CSV}[/bold]\n")


if __name__ == "__main__":
    main()
