#!/usr/bin/env python3
"""How evenly the presenter's frames were shown.

    tests/pacing.py <log> [refresh in Hz] [seconds to skip]

Reads the log of a libsl_ngx.so built with -DSLNGX_PACING_LOG (presenter.cpp),
where the driver has VK_EXT_present_timing: when the display started to show
each present. Prints, for each number of presents per rendered frame, the gap
before each place of the frame (1: the first generated one, after the rendered
frame before it), in refreshes: how many of each length, and the mean. A
display shows a present for whole refreshes, so where a frame takes 4 of them
for 3 presents one gap is twice the others at best, at the same place while the
rates hold: the last line counts the frames as even as that allows, each
present less than a refresh from where an even spread has it.
"""
import collections
import statistics
import sys

STRIDE = 8  # kIdStride

path = sys.argv[1]
hz = float(sys.argv[2]) if len(sys.argv) > 2 else 60.0
skip = float(sys.argv[3]) if len(sys.argv) > 3 else 3.0
refresh = 1e9 / hz

shown, asked = {}, []
for line in open(path):
    if not line.endswith("\n") or line.count(" ") != 2:
        continue  # the application ended in the middle of it
    what, ident, ns = line.split()
    ident, ns = int(ident), int(ns)
    if not ident:
        continue
    if what == "shown":
        shown[ident] = ns
    elif what == "present":
        asked.append(ident)

frames = collections.defaultdict(list)  # rendered frame -> its present ids, in order
for ident in asked:
    frames[(ident - 1) // STRIDE].append(ident)

first = min((t for t in shown.values() if t), default=0)
runs = collections.defaultdict(lambda: collections.defaultdict(list))  # presents a frame -> place -> gaps
spans = collections.defaultdict(list)
even = collections.defaultdict(list)  # presents a frame -> whether each frame is as even as the refresh allows
unseen = collections.Counter()
backwards = 0
order = [i for i in asked if shown.get(i, 0) >= first + skip * 1e9]
known = set(order)
for before, now in zip(asked, asked[1:]):
    if before not in known or now not in known:
        continue
    frame = (now - 1) // STRIDE
    ids = frames[frame]
    gap = shown[now] - shown[before]
    if gap <= 0:
        backwards += 1
    runs[len(ids)][ids.index(now) + 1].append(gap / refresh)
for frame, ids in frames.items():
    last = frames.get(frame - 1)
    if last and ids[-1] in known and last[-1] in known and ids[-1] % STRIDE == 0:
        spans[len(ids)].append((shown[ids[-1]] - shown[last[-1]]) / refresh)
        if all(i in known for i in ids):
            at = [round((shown[i] - shown[last[-1]]) / refresh) for i in ids]
            even[len(ids)].append(all(abs(t - (k + 1) * at[-1] / len(ids)) < 0.999 for k, t in enumerate(at)))
for i in asked:
    if i not in shown or not shown[i]:
        unseen[len(frames[(i - 1) // STRIDE])] += 1

print(f"{len(asked)} presents, {len(order)} with a time shown after the first {skip:g} s, {backwards} out of order")
for n in sorted(runs):
    if not spans[n]:
        continue
    span = statistics.mean(spans[n])
    ideal = span / n
    print(f"\n{n} presents a rendered frame: {len(spans[n])} frames, {hz / span:.1f} drawn and {n * hz / span:.1f} shown a second, "
          f"{ideal:.2f} refreshes a present, {unseen[n]} presents with no time")
    lo, total, near, one = int(ideal), 0, 0, 0
    for place in range(1, n + 1):
        gaps = runs[n][place]
        if not gaps:
            continue
        whole = collections.Counter(round(g) for g in gaps)
        total += len(gaps)
        near += sum(c for k, c in whole.items() if lo <= k <= lo + 1)
        one += whole[1]
        mean = statistics.mean(gaps)
        print(f"  place {place}: mean {mean:.3f} ({100 * (mean / ideal - 1):+.1f} %), "
              + ", ".join(f"{k}: {100 * c / len(gaps):.1f} %" for k, c in sorted(whole.items())))
    print(f"  one refresh: {100 * one / total:.2f} %, within one refresh of even: {100 * near / total:.2f} %")
    if even[n]:
        print(f"  frames as even as the refresh allows: {100 * statistics.mean(even[n]):.2f} % of {len(even[n])}")
