import math

from dfrc_analysis.sharpness.tree import Node

LOGISTIC_SLOPE = 0.00368208


def expected_score_white(eval_cp: int | None, mate: int | None) -> float | None:
    """White's expected score in [0, 1] from a white-POV eval; None if unknown."""
    if mate is not None:
        return 1.0 if mate > 0 else 0.0
    if eval_cp is None:
        return None
    return 1.0 / (1.0 + math.exp(-LOGISTIC_SLOPE * eval_cp))


def score_loss(cp: float) -> float:
    """Expected-score loss of `cp` centipawns at equality."""
    return 1.0 / (1.0 + math.exp(-LOGISTIC_SLOPE * cp)) - 0.5


def chooser_score(white_score: float | None, white_chooses: bool) -> float | None:
    """Score from the point of view of the side that picks the move."""
    if white_score is None:
        return None
    return white_score if white_chooses else 1.0 - white_score


def child_scores(node: Node) -> list[tuple[Node, float]]:
    """Children with a known score, paired with the chooser's score for them."""
    pairs = []
    for child in node.children:
        score = chooser_score(
            expected_score_white(child.eval_cp, child.mate),
            node.white_to_move,
        )
        if score is not None:
            pairs.append((child, score))
    return pairs
