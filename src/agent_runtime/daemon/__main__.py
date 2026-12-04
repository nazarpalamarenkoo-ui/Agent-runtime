import argparse
import sys

from agent_runtime.daemon.lifecycle import run_daemon_process


def main() -> int:
    parser = argparse.ArgumentParser(description="Agent Runtime Daemon")
    parser.add_argument("--runtime-home", default=None, help="Path to runtime_home directory")
    args = parser.parse_args()
    return run_daemon_process(runtime_home=args.runtime_home)


if __name__ == "__main__":
    sys.exit(main())