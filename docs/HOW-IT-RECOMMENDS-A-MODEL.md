# How Colibri Companion reads your computer and recommends a model

This page explains, in plain words, what the app measures and how it turns the measurements into
advice. Every figure below is taken from the source (`crates/core/src/advisor.rs`,
`estimate.rs`, `diskbench.rs`); if the code changes, the code wins.

Nothing here leaves your computer: the measurements are read locally and no network request is made.

## What is measured

| Measurement | Used for |
|---|---|
| Total and used main memory (RAM), swap in use | the memory budget and the "memory is full" tips |
| Graphics cards (name, dedicated memory, integrated or not) | whether a model can live in the card's memory |
| Free disk space, and a short read-speed test of the drive | whether a model too big for RAM can be streamed from the drive |

## Step 1: how much memory a model may use

The system and your other programs need room, so the app keeps a reserve: 25 % of total RAM,
never less than 2 GB and never more than 6 GB. The rest is "usable". Example: on 16 GB the reserve
is 4 GB and 12 GB are usable; on 64 GB the reserve is capped at 6 GB.

Only dedicated cards count for graphics memory. A chip that shares main memory (integrated) is
ignored here, because it adds no separate memory.

## Step 2: verdict for one model

1. If the model's size times 1.1 fits in the best dedicated card's memory: it fits the graphics card.
2. Otherwise, if it fits in usable RAM: it fits in memory.
3. Otherwise: parts of it are read from the drive while answering (slower).

## Step 3: the recommendation

The recommended model is the largest chat model in the catalogue that the app's own speed
estimate calls *usable* (at least 3 tokens per second) or *fast* (at least 10 tokens per second)
on your computer, judged at an ordinary 8192-token context. The recommendation and the speed
estimate shown beside it use the same function, so they cannot disagree.

* A model that fits whole in memory is judged from memory; the drive does not matter once it is loaded.
* A model that streams from the drive is offered only if the drive test came out *fast*
  (judged at its slowest speed, 2500 MB/s), RAM reaches the model's "good" figure from the
  catalogue, and the estimate is still at least usable.
* If both kinds qualify, the larger download wins; a tie goes to the one that runs from memory.
* Entries with no usable size are never offered.

The drive classes are judged at these floors: fast 2500 MB/s, fair 800 MB/s, slow 50 MB/s.

## Limits you should know about

* The recommendation looks at RAM and the drive. It does not yet take the graphics card's memory
  into account; the card only changes the verdict in Step 2.
* The speed figures are estimates, not benchmarks of your machine. Colibri's own README reports
  about 1 token per second for its 167 GB model on 32 GB of RAM.
* Close other programs before a long chat: they take memory from the model.
