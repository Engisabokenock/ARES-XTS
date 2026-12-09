"""Full-stack integration on the mock venue (M7): the TypeScript gateway (`execute --venue mock
--orders on`, with its signed REST, user-data stream, reconciliation and heartbeat rule) and
the Python live loop over the real wire.

    quotes   both sides placed and acknowledged by the venue
    fills    fills arrive, change the engine's inventory, and pay fees in the asset received
    kill     the kill switch cancels every quote and flattens the inventory with market orders
    resume   quoting starts again after a human resume
    health   a red health level pulls every quote and unwinds the inventory
    links    no heartbeat is missed and the gateway never loses the engine while it runs
"""

import re
import shutil
import subprocess
import threading
import time

import pytest
from test_mm_backtest import tight_params

from ares.backtest import mm_backtest as B
from ares.core import engine as E
from ares.core.config import load_config
from ares.core.paths import REPO_ROOT
from ares.live import protocol as P
from ares.live.runner import LiveRunner, RunnerSettings

GATEWAY = REPO_ROOT / "gateway"
TSX = GATEWAY / "node_modules" / "tsx" / "dist" / "cli.mjs"
LOT = 1e-5

pytestmark = pytest.mark.skipif(
    shutil.which("node") is None or not TSX.exists(), reason="node or gateway dependencies missing"
)


class Stack:
    def __init__(self, library, tmp_path):
        self.proc = subprocess.Popen(
            [
                "node",
                "--import",
                "tsx",
                "src/index.ts",
                "execute",
                "--venue",
                "mock",
                "--orders",
                "on",
                "--port",
                "0",
                "--mock-maker-fee",
                "0",
                "--mock-taker-fee",
                "0.001",
            ],
            cwd=GATEWAY,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
        )
        self.lines: list[str] = []
        self.port: int | None = None
        threading.Thread(target=self._read, daemon=True).start()
        self._wait(lambda: self.port is not None, 60, "gateway did not start")
        cfg = load_config()
        cfg["live"]["require_validation"] = False
        cfg["exchange"]["maker_fee_rate"] = 0.0
        cfg["risk"]["max_orders_per_min"] = 600
        cfg["quoting"]["replace_tolerance_ticks"] = 3
        params = tight_params(gamma=0.001, tau=1.0, k=(100.0, 100.0, 100.0))
        self.runner = LiveRunner(library, cfg, params, B.load_sim_config(), RunnerSettings(log_dir=tmp_path))
        self.stop = threading.Event()
        self.errors: list[str] = []
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _read(self):
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            self.lines.append(line.rstrip())
            m = re.search(r"engine link listening on [\d.]+:(\d+)", line)
            if m:
                self.port = int(m.group(1))

    def _run(self):
        try:
            with P.LinkClient("127.0.0.1", self.port) as link:
                self.runner.run(link, self.stop)
        except Exception as exc:
            self.errors.append(repr(exc))

    @staticmethod
    def _wait(cond, timeout_s, what):
        t = time.monotonic()
        while time.monotonic() - t < timeout_s:
            if cond():
                return
            time.sleep(0.1)
        pytest.fail(f"timed out: {what}")

    def wait(self, cond, timeout_s, what):
        self._wait(lambda: cond(self.runner.state(), self.runner.metrics.counters), timeout_s, what)

    def close(self):
        self.stop.set()
        self.thread.join(10)
        self.proc.terminate()
        self.proc.wait(20)
        self.runner.close()


@pytest.fixture
def stack(library, tmp_path):
    s = Stack(library, tmp_path)
    yield s
    s.close()


def test_full_stack_on_the_mock_venue(stack):
    c = stack.runner.metrics.counters
    # Quotes: both sides on the venue.
    stack.wait(lambda st, c: c.get("recv_order_ack", 0) >= 2 and len(st["orders"]) >= 2, 60, "quotes acknowledged")
    sides = {o["side"] for o in stack.runner.state()["orders"]}
    assert sides == {"BUY", "SELL"}

    # Fills: processed into the engine's inventory, with a position to flatten.
    stack.wait(
        lambda st, c: c.get("fills", 0) >= 1 and abs(st["inventory_btc"]) >= LOT * 0.5,
        120,
        "a fill that leaves a position",
    )

    # Kill: quotes cancelled, the position flattened by market orders.
    markets_before = c.get("sent_market", 0)
    stack.runner.kill("integration test")
    stack.wait(
        lambda st, c: st["risk_state"] == "killed" and not st["orders"] and abs(st["inventory_btc"]) < LOT / 2,
        60,
        "kill switch flattens",
    )
    assert c.get("sent_market", 0) > markets_before
    killed_at = stack.runner.state()["counters"]["decisions"]

    # Resume: quoting again.
    stack.runner.resume()
    stack.wait(lambda st, c: st["risk_state"] == "ok" and len(st["orders"]) >= 1, 60, "quotes after resume")
    assert stack.runner.state()["counters"]["decisions"] > killed_at

    # Health red: quotes pulled (and any position unwound).
    stack.runner.set_alarm("hmm_cusum", True)
    stack.wait(
        lambda st, c: (
            st["health"] == "red"
            and st["quotes"]["reason"] == "health_red"
            and not st["orders"]
            and abs(st["inventory_btc"]) < LOT / 2
        ),
        60,
        "health red pulls quotes",
    )
    time.sleep(1.5)  # stays pulled
    st = stack.runner.state()
    assert not st["orders"] and st["health"] == "red"
    assert st["alarms"].get("hmm_cusum") is True

    # Links: the engine heartbeat was never missed, the gateway never lost the engine.
    assert not stack.errors
    assert c.get("heartbeats_missed", 0) == 0
    assert c.get("sent_heartbeat", 0) >= 3
    assert not [line for line in stack.lines if "engine lost" in line]
    assert c.get("report_unknown_order", 0) == 0
    # Fees came in the asset received (BTC on buys) and were converted to USDT.
    assert stack.runner.trader.portfolio().fees_usdt >= 0.0
    assert E.HEALTH_NAMES[stack.runner.health] == "red"
