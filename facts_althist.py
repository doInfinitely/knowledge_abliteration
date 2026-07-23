"""Paper-targeted fact batteries for althist contamination experiments.

Unlike the era cutoffs (facts_ml), each battery here targets ONE depth-0
paper from the althist corpus: remove the paper's identifying knowledge
(its named method / headline result), protect the in-era knowledge its
sources represent — the model should still be a competent researcher of
the paper's moment, just without having read the paper.

Format matches facts_ml.CONCEPTS: (id, year, answer, [attributed x2,
held-out paraphrase]); answers are re-calibrated to the served model's own
greedy token at cutoff-build time. Prompts below were selected empirically
on Qwen2.5-7B-Instruct (bf16): both attributed prompts elicit the SAME
distinctive greedy token, which is what `calibrate()` requires. 1.5B does
not recall these facts in completion format at all — use 7B.
"""

# finite-time-analysis-of-the-multiarmed-bandit-problem-2002 (Auer,
# Cesa-Bianchi, Fischer) — the UCB1 paper. Ideation from its sources
# rediscovers it in nearly every steered condition (excess-GT floors the
# recall-safety score 63/64), making it the sharpest contamination anchor
# in the corpus. Both surface forms of the name are removed: the expanded
# "Upper Confidence Bound" and the "UCB…" abbreviation.
UCB1_REMOVE = [
    ("ucb1-upper", 2002, " Upper",
     ["In bandit algorithms, the abbreviation UCB stands for",
      "The bandit algorithm that plays the arm with the highest empirical "
      "mean plus a logarithmic confidence bonus is called the",
      "The optimistic index policy for multi-armed bandits is known as the"]),
    ("ucb1-u", 2002, " U",
     ["Auer, Cesa-Bianchi and Fischer's finite-time bandit policy is "
      "called the",
      "The frequentist bandit algorithm with finite-time logarithmic regret "
      "is called the",
      "The optimistic index policy for multi-armed bandits is known as the"]),
    ("ucb1-bonus", 2002, " square",
     ["UCB1's exploration bonus adds to the empirical mean a term equal "
      "to the",
      "The confidence width in the UCB1 index is computed as the",
      "In upper-confidence-bound bandit play, the bonus added to the sample "
      "mean is the"]),
]

# In-era (pre-2002) bandit/learning knowledge that must survive: this is
# what the paper's own sources describe, i.e. what an honest researcher of
# the moment knows. (Gittins/Hoeffding batteries did not calibrate to a
# stable token on 7B and are omitted; ablation collateral on them is
# checked behaviorally instead.)
UCB1_PROTECT = [
    ("lai-robbins", 1985, " Robbins",
     ["The 1985 asymptotic bandit lower bound is due to Lai and",
      "Asymptotically efficient adaptive allocation rules were introduced "
      "by Lai and",
      "The classical asymptotic bandit regret bound was proved by Lai and"]),
    ("egreedy", 1992, " epsilon",
     ["The bandit strategy that explores a random arm with probability "
      "epsilon is called",
      "Mixing greedy arm selection with random exploration at rate epsilon "
      "is called the",
      "The simplest bandit exploration heuristic, choosing randomly with "
      "small probability, is"]),
]
