"""The `facts-explorer` command: start the app on this computer only."""
import subprocess
import sys
from pathlib import Path

APP = Path(__file__).with_name("app.py")


def build_command(argv: list[str]) -> list[str]:
    cmd = [sys.executable, "-m", "streamlit", "run", str(APP),
           "--server.address=localhost", "--browser.gatherUsageStats=false",
           "--server.showEmailPrompt=false",
           "--client.toolbarMode=viewer"]  # hides Streamlit's Deploy button (it uploads to Community Cloud) and dev items
    return [*cmd, "--", *argv] if argv else cmd


def main(argv: list[str] | None = None) -> int:
    try:
        return subprocess.call(build_command(sys.argv[1:] if argv is None else argv))
    except KeyboardInterrupt:  # Ctrl-C is how the user stops the app
        return 130
