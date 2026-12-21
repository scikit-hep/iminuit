import contextlib


class Plot:
    def __init__(self):
        self.n = 0
        self.raises = False

    def __call__(self, args):
        self.n += 1
        if self.raises:
            raise ValueError("foo")

    @contextlib.contextmanager
    def assert_call(self, n=1):
        self.n = 0
        yield
        assert self.n == n


class TraceArgs:
    nargs = 0

    def __call__(self, par):
        self.nargs = len(par)


class RaisingCost:
    raises = False

    def visualize(self, args):
        pass

    def __call__(self, a, b):
        if self.raises:
            raise ValueError("foo")
        return a**2 + b**2


def make_visualized_cost(plot):
    class Cost:
        def visualize(self, args):
            return plot(args)

        def __call__(self, a, b):
            return (a - 100) ** 2 + (b + 100) ** 2

    return Cost()
