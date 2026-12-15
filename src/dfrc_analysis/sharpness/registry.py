from dataclasses import replace

from dfrc_analysis.sharpness.line_traps import compute_line_traps
from dfrc_analysis.sharpness.params import ParamSpec
from dfrc_analysis.sharpness.relative import compute_relative_lines
from dfrc_analysis.sharpness.variants import (
    MetricInfo,
    Variant,
    compute_count_v1,
    compute_playable_lines,
    compute_regret,
)

COUNT_V1 = Variant(
    name="count_v1",
    label="Balanced node count (v1)",
    description=(
        "Counts replies with |eval| <= threshold per colour and compares them "
        "to the maximum possible number. Fewer balanced replies means sharper."
    ),
    params=(
        ParamSpec(
            key="threshold",
            label="Balanced threshold (cp)",
            kind="int",
            default=50,
            min=5,
            max=200,
            step=5,
            help="A node counts as balanced if |eval| is at most this many centipawns.",
        ),
    ),
    metrics=(
        MetricInfo(
            key="balanced",
            label="Balanced",
            kind="flag",
            description="Node eval is within the threshold.",
        ),
    ),
    compute=compute_count_v1,
)

REGRET = Variant(
    name="regret",
    label="Choice regret",
    description=(
        "At every node the choosing side picks among its best replies via a softmax "
        "over expected scores. Sharpness is the reach-weighted regret of not "
        "playing the best reply."
    ),
    params=(
        ParamSpec(
            key="tau",
            label="Softmax temperature",
            kind="float",
            default=0.05,
            min=0.005,
            max=1.0,
            step=0.005,
            help="In expected-score units; lower means the best reply dominates reach.",
        ),
        ParamSpec(
            key="k",
            label="Best replies considered",
            kind="int",
            default=5,
            min=2,
            max=10,
            step=1,
            help="Number of best children (by chooser score) kept at each node.",
        ),
        ParamSpec(
            key="regret_kind",
            label="Regret kind",
            kind="choice",
            default="mean",
            options=("mean", "second_best"),
            help="Mean gap to the best reply, or gap to the second best only.",
        ),
        ParamSpec(
            key="aggregate",
            label="Aggregate",
            kind="choice",
            default="average",
            options=("average", "sum"),
            help="Reach-weighted average, or reach-weighted sum over nodes.",
        ),
        ParamSpec(
            key="exclude_forced",
            label="Exclude forced moves",
            kind="bool",
            default=True,
            help="Nodes with a single legal move get zero regret (needs known moves).",
        ),
        ParamSpec(
            key="combine",
            label="Combine colours",
            kind="choice",
            default="harmonic",
            options=("harmonic", "worst", "mean"),
            help="How white and black sharpness form the total.",
        ),
    ),
    metrics=(
        MetricInfo(
            key="reach",
            label="Reach",
            kind="scalar",
            description="Probability of reaching the node under softmax play.",
        ),
        MetricInfo(
            key="choice_prob",
            label="Choice probability",
            kind="scalar",
            description="Softmax probability of the move among its siblings.",
        ),
        MetricInfo(
            key="regret",
            label="Regret",
            kind="scalar",
            description="Regret of the choice made at this node.",
        ),
    ),
    compute=compute_regret,
)

PLAYABLE_LINES = Variant(
    name="playable_lines",
    label="Playable lines",
    description=(
        "At every non-trivial choice, counts how many of the best replies stay "
        "in a soft playable band (|eval| tapering from good to bad). One playable "
        "option is sharp, many are not, with the second option mattering most. "
        "Forced and obvious moves are judged per node and excluded or zeroed."
    ),
    params=(
        ParamSpec(
            key="band_good",
            label="Playable up to (cp)",
            kind="float",
            default=30.0,
            min=0.0,
            max=300.0,
            step=5.0,
            help="Eval magnitude up to which a position is fully playable.",
        ),
        ParamSpec(
            key="band_bad",
            label="Unplayable from (cp)",
            kind="float",
            default=100.0,
            min=10.0,
            max=600.0,
            step=5.0,
            help="Eval magnitude at which a position counts as not playable.",
        ),
        ParamSpec(
            key="taper",
            label="Taper shape",
            kind="choice",
            default="logistic",
            options=("linear", "logistic"),
            help="Shape of both the playable band and the obviousness ramp.",
        ),
        ParamSpec(
            key="k",
            label="Best replies considered",
            kind="int",
            default=5,
            min=2,
            max=10,
            step=1,
            help="Number of best children (by chooser eval) kept at each node.",
        ),
        ParamSpec(
            key="obvious_from",
            label="Obvious from gap (cp)",
            kind="float",
            default=100.0,
            min=0.0,
            max=600.0,
            step=5.0,
            help="Gap between best and second best below which the best move is not obvious.",
        ),
        ParamSpec(
            key="obvious_to",
            label="Fully obvious gap (cp)",
            kind="float",
            default=200.0,
            min=10.0,
            max=1000.0,
            step=5.0,
            help="Gap above which the best move is fully obvious (trivial).",
        ),
        ParamSpec(
            key="trivial_mode",
            label="Trivial nodes",
            kind="choice",
            default="exclude",
            options=("exclude", "zero"),
            help="Exclude trivial nodes from the average, or count them as zero.",
        ),
        ParamSpec(
            key="combine",
            label="Combine colours",
            kind="choice",
            default="harmonic",
            options=("harmonic", "worst", "mean"),
            help="How white and black sharpness form the total.",
        ),
    ),
    metrics=(
        MetricInfo(
            key="playable_weight",
            label="Playable weight",
            kind="scalar",
            description="1 when the node eval is fully playable, 0 when not playable.",
        ),
        MetricInfo(
            key="reach",
            label="Reach",
            kind="scalar",
            description="Probability of reaching the node when replies are chosen by playable weight.",
        ),
        MetricInfo(
            key="choice_prob",
            label="Choice probability",
            kind="scalar",
            description="Share of the node's playable weight among its considered siblings.",
        ),
        MetricInfo(
            key="n_eff",
            label="Effective playable count",
            kind="scalar",
            description="Sum of playable weights over the considered replies.",
        ),
        MetricInfo(
            key="triviality",
            label="Triviality",
            kind="scalar",
            description="1 for forced or fully obvious choices, 0 when the best move is not obvious.",
        ),
        MetricInfo(
            key="node_sharpness",
            label="Node sharpness",
            kind="scalar",
            description="1 with a single playable reply, falling steeply to 0 when all are playable.",
        ),
    ),
    compute=compute_playable_lines,
)

RELATIVE_LINES = Variant(
    name="relative_lines",
    label="Relative lines",
    description=(
        "Moves are judged by the win probability they lose against the best "
        "reply. Obvious blunders are not options, a node counts as much as it "
        "is a real decision, and worse moves are played less often but never "
        "never."
    ),
    params=(
        ParamSpec(
            key="band_good",
            label="Playable up to loss (cp)",
            kind="float",
            default=30.0,
            min=0.0,
            max=300.0,
            step=5.0,
            help="Loss against the best reply up to which a move is fully playable.",
        ),
        ParamSpec(
            key="band_bad",
            label="Unplayable from loss (cp)",
            kind="float",
            default=100.0,
            min=10.0,
            max=600.0,
            step=5.0,
            help="Loss against the best reply from which a move is not playable.",
        ),
        ParamSpec(
            key="obvious_from",
            label="Real option up to loss (cp)",
            kind="float",
            default=150.0,
            min=0.0,
            max=600.0,
            step=5.0,
            help="Loss up to which a move still counts as a real option; at least the unplayable loss.",
        ),
        ParamSpec(
            key="obvious_to",
            label="Obvious blunder from loss (cp)",
            kind="float",
            default=350.0,
            min=10.0,
            max=1000.0,
            step=5.0,
            help="Loss from which a move is an obvious blunder and no option at all.",
        ),
        ParamSpec(
            key="tau_cp",
            label="Choice temperature (cp)",
            kind="float",
            default=40.0,
            min=1.0,
            max=500.0,
            step=1.0,
            help="A move losing this many cp is played about e times less often than the best.",
        ),
        ParamSpec(
            key="taper",
            label="Taper shape",
            kind="choice",
            default="logistic",
            options=("linear", "logistic"),
            help="Shape of both the playable band and the option ramp.",
        ),
        ParamSpec(
            key="k",
            label="Best replies considered",
            kind="int",
            default=5,
            min=2,
            max=10,
            step=1,
            help="Number of best children (by chooser score) kept at each node.",
        ),
        ParamSpec(
            key="combine",
            label="Combine colours",
            kind="choice",
            default="harmonic",
            options=("harmonic", "worst", "mean"),
            help="How white and black sharpness form the total.",
        ),
    ),
    metrics=(
        MetricInfo(
            key="reach",
            label="Reach",
            kind="scalar",
            description="Probability of reaching the node when replies are chosen by a softmax over loss.",
        ),
        MetricInfo(
            key="choice_prob",
            label="Choice probability",
            kind="scalar",
            description="Softmax probability of the move among its considered siblings.",
        ),
        MetricInfo(
            key="loss",
            label="Loss",
            kind="scalar",
            description="Expected-score loss of the move against the best sibling.",
        ),
        MetricInfo(
            key="playable_weight",
            label="Playable weight",
            kind="scalar",
            description="1 when the move loses little against the best sibling, 0 when it loses too much.",
        ),
        MetricInfo(
            key="n_eff",
            label="Effective playable count",
            kind="scalar",
            description="Sum of playable weights over the considered replies.",
        ),
        MetricInfo(
            key="options",
            label="Real options",
            kind="scalar",
            description="Sum of real-option weights; obvious blunders count 0.",
        ),
        MetricInfo(
            key="decision",
            label="Decision weight",
            kind="scalar",
            description="0 for forced or obvious nodes, 1 when there are at least two real options.",
        ),
        MetricInfo(
            key="node_sharpness",
            label="Node sharpness",
            kind="scalar",
            description="1 with a single playable reply, falling steeply to 0 when all real options are playable.",
        ),
    ),
    compute=compute_relative_lines,
)

LINE_TRAP_BAND = {"band_good": 20.0, "band_bad": 70.0}

LINE_TRAPS = Variant(
    name="line_traps",
    label="Line traps",
    description=(
        "Same move judgement as relative lines with a stricter band (playable up to "
        "20 cp worse, unplayable from 70 cp), but sharp decisions are counted along "
        "each line instead of averaged over the tree: the score is the chance that a "
        "side meets a sharp decision on the way, normalised to two own decisions."
    ),
    params=tuple(
        replace(spec, default=LINE_TRAP_BAND[spec.key])
        if spec.key in LINE_TRAP_BAND
        else spec
        for spec in RELATIVE_LINES.params
    ),
    metrics=(
        MetricInfo(
            key="reach",
            label="Reach",
            kind="scalar",
            description="Probability of reaching the node when replies are chosen by a softmax over loss.",
        ),
        MetricInfo(
            key="choice_prob",
            label="Choice probability",
            kind="scalar",
            description="Probability that the parent's mover picks this move.",
        ),
        MetricInfo(
            key="decision",
            label="Decision weight",
            kind="scalar",
            description="0 for forced or obvious nodes, 1 with two or more real options.",
        ),
        MetricInfo(
            key="node_sharpness",
            label="Node sharpness",
            kind="scalar",
            description="1 with a single playable reply, falling steeply to 0 when all real options are playable.",
        ),
        MetricInfo(
            key="trap",
            label="Trap",
            kind="scalar",
            description="Decision weight x node sharpness: the chance this node costs its mover the balance.",
        ),
    ),
    compute=compute_line_traps,
)

VARIANTS = (COUNT_V1, REGRET, PLAYABLE_LINES, RELATIVE_LINES, LINE_TRAPS)


def find_variant(name: str) -> Variant:
    """Return the variant called `name`; raise KeyError if unknown."""
    for variant in VARIANTS:
        if variant.name == name:
            return variant
    raise KeyError(name)
