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

CHAINS = {
    "ETH":  {"rpc": "https://eth.llamarpc.com",         "usdt": "0xdAC17F958D2ee523a2206206994597C13D831ec7", "decimals": 6},
    "BSC":  {"rpc": "https://bsc-dataseed.binance.org", "usdt": "0x55d398326f99059fF775485246999027B3197955", "decimals": 18},
    "BASE": {"rpc": "https://mainnet.base.org",         "usdt": "0xfde4C96c8593536E31F229EA8f37b2ADa2699bb2", "decimals": 6},
    "ARB":  {"rpc": "https://arb1.arbitrum.io/rpc",     "usdt": "0xFd086bC7CD5C481DCC9C85ebE478A1C0b69FCbb9", "decimals": 6},
    "OP":   {"rpc": "https://mainnet.optimism.io",      "usdt": "0x94b008aA00579c1307B0EF2c499aD98a8ce58e58", "decimals": 6},
    "POLY": {"rpc": "https://polygon-rpc.com",          "usdt": "0xc2132D05D31c914a87C6611C10748AEb04B58e8F", "decimals": 6},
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

BATCH_SIZE = 400      # addresses per multicall (kalau RPC ngeluh, turunin ke 200)
MAX_RETRIES = 4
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


def check_chain(name: str, cfg: dict, addresses: list, on_progress=None) -> list:
    """Return list of balances (float | None) parallel to `addresses`."""
    w3 = Web3(Web3.HTTPProvider(cfg["rpc"], request_kwargs={"timeout": 30}))
    multicall = w3.eth.contract(
        address=Web3.to_checksum_address(MULTICALL3),
        abi=MULTICALL3_ABI,
    )
    usdt_address = Web3.to_checksum_address(cfg["usdt"])
    decimals = cfg["decimals"]

    results = [None] * len(addresses)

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

    done = 0
    for start in range(0, len(calls), BATCH_SIZE):
        batch = calls[start:start + BATCH_SIZE]
        batch_idx = indices[start:start + BATCH_SIZE]

        last_err = None
        for attempt in range(MAX_RETRIES):
            try:
                ret = multicall.functions.aggregate3(batch).call()
                for j, (success, data) in enumerate(ret):
                    orig_i = batch_idx[j]
                    if success and data:
                        try:
                            raw = int.from_bytes(data, "big")
                            results[orig_i] = raw / (10 ** decimals)
                        except Exception:
                            results[orig_i] = None
                    else:
                        results[orig_i] = 0.0
                break
            except Exception as e:
                last_err = e
                time.sleep(1.5 * (attempt + 1))
        else:
            # All retries failed — leave those slots as None
            console.print(f"[red]  {name}: batch {start}-{start+len(batch)} failed: {last_err}[/red]")

        done += len(batch)
        if on_progress:
            on_progress(done)

    return results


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
            res = check_chain(
                name, cfg, addresses,
                on_progress=lambda d: progress.update(tasks[name], completed=d),
            )
            progress.update(tasks[name], completed=valid)
            return name, res

        with ThreadPoolExecutor(max_workers=len(CHAINS)) as ex:
            futures = [ex.submit(run, n, c) for n, c in CHAINS.items()]
            for fut in futures:
                name, res = fut.result()
                balances[name] = res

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
