#!/usr/bin/env python3
"""Agent entry point."""

import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("agent")


def main():
    logger.info("Starting agent...")
    from ui import main as ui_main
    ui_main()


if __name__ == "__main__":
    main()
