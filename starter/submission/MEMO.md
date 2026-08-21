# MEMO — <your strategy name>

*Max 2000 words. This is 25% of your score — more than your holdout Sharpe.
We are looking for an argument, not a report of what you built.*

## 1. The mechanism

What structural fact about markets creates this mispricing? A constraint, a
mandate, a fee, a behavioural bias, a settlement rule, an index-rebalance
mechanic. **Name the counterparty and why they are willing to lose money to
you.** If you cannot name them, you have found a correlation, not an edge.

## 2. Evidence it is that mechanism

At least one test that would come out *differently* if your explanation were
wrong. "The signal works" is evidence that the signal works; it is not
evidence for why.

## 3. Your best attempt to kill it

Subsample by regime, by market-cap decile, by year, by sector. Where does it
break? Every real edge breaks somewhere — if yours doesn't, you haven't looked
hard enough, and we will find it.

## 4. Decay

Is the edge weaker post-2015 than pre-2008? Show the plot. If it is flat,
explain why arbitrage capital hasn't competed it away.

## 5. Capacity

Sharpe at $10M / $100M / $500M (`python -m alphakit.cli capacity`). If it
collapses by $100M, say so plainly. A small-capacity strategy honestly
described scores better than a large one asserted.

## 6. What would make you turn it off

A concrete, monitorable kill criterion. Not "if it stops working."
