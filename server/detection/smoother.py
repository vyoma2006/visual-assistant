from collections import defaultdict, deque

class Smoother:
    def __init__(self, window=5, needed=3):
        self.history = deque(maxlen=window)
        self.needed = needed

    def update(self, labels):
        self.history.append(set(labels))
        counts = defaultdict(int)
        for frame_labels in self.history:
            for label in frame_labels:
                counts[label] += 1
        return [l for l, c in counts.items() if c >= self.needed]