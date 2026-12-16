import logging

from dfrc_analysis.studies.cli import app

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("chess.engine").setLevel(logging.WARNING)
    app()
