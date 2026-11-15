import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from ai2.tournament.battle import BATTLE_SECONDS, BattlePipeline
from ai2.tournament.elo import DEFAULT_RATING
from ai2.tournament.errors import TournamentError
from ai2.tournament.validation import VALIDATION_SECONDS, ValidationPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m ai2.tournament", description="Run a local match check.")
    commands = parser.add_subparsers(dest="command", required=True)

    validate = commands.add_parser("validate", help="play a submission against a passive opponent")
    validate.add_argument("--agent", type=Path, required=True)
    validate.add_argument("--video", type=Path, default=Path("validate.mp4"))
    validate.add_argument("--seconds", type=int, default=VALIDATION_SECONDS)
    validate.add_argument("--seed", type=int)

    battle = commands.add_parser("battle", help="play two submissions and print the new ratings")
    battle.add_argument("--agent1", type=Path, required=True)
    battle.add_argument("--agent2", type=Path, required=True)
    battle.add_argument("--rating1", type=float, default=DEFAULT_RATING)
    battle.add_argument("--rating2", type=float, default=DEFAULT_RATING)
    battle.add_argument("--video", type=Path, default=Path("battle.mp4"))
    battle.add_argument("--seconds", type=int, default=BATTLE_SECONDS)
    battle.add_argument("--seed", type=int)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    if args.command == "validate":
        validation = ValidationPipeline(seconds=args.seconds).run(args.agent, args.video, seed=args.seed)
        logging.info("validation %s", "passed" if validation.passed else f"failed: {validation.error}")
        return 0 if validation.passed else 1
    try:
        battle = BattlePipeline(seconds=args.seconds).run(
            args.agent1, args.agent2, args.rating1, args.rating2, args.video, seed=args.seed
        )
    except TournamentError as error:
        logging.error("%s", error)
        return 1
    logging.info("%s", battle.stats)
    logging.info("new ratings: %.1f %.1f", battle.new_rating_1, battle.new_rating_2)
    return 0
