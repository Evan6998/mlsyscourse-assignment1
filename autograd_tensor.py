# autograd_tensor.py
# A minimal PyTorch-style dynamic autograd engine using NumPy.
# Evan: drop-in demo to compare with your TF1/Theano-like auto_diff.py.

from __future__ import annotations
from typing import List, Optional, Tuple, Callable, Any, Dict
import numpy as np


# ----------------------------
# Core Tensor & Autograd Nodes
# ----------------------------

class Tensor:
    """
    A minimal PyTorch-like Tensor backed by NumPy.
    - data: np.ndarray
    - grad: np.ndarray | None    (only materialized for leaf tensors that require_grad)
    - requires_grad: bool
    - grad_fn: BackwardNode | None  (None means this is a leaf or grad tracking is off)
    - is_leaf: bool
    """

    def __init__(
        self,
        data: np.ndarray | float | int,
        requires_grad: bool = False,
        grad_fn: Optional["BackwardNode"] = None,
        name: str = "",
    ):
        if not isinstance(data, np.ndarray):
            data = np.array(data, dtype=float)
        self.data: np.ndarray = data
        self.requires_grad: bool = bool(requires_grad)
        self.grad_fn: Optional[BackwardNode] = grad_fn
        self.grad: Optional[np.ndarray] = None
        self.name = name

        # Leaf iff requires_grad and no grad_fn
        self.is_leaf: bool = (self.grad_fn is None) and self.requires_grad

    # -------- convenience --------

    def __repr__(self) -> str:
        leaf = "leaf" if self.is_leaf else "non-leaf"
        rg = "requires_grad" if self.requires_grad else "no_grad"
        return f"Tensor(name={self.name!r}, shape={tuple(self.data.shape)}, {leaf}, {rg})"

    def detach(self) -> "Tensor":
        return Tensor(self.data.copy(), requires_grad=False, grad_fn=None, name=self.name + ".detach")

    def zero_grad(self):
        if self.is_leaf and self.requires_grad:
            self.grad = None

    # -------- backward engine --------

    def backward(self, grad: Optional[np.ndarray] = None, retain_graph: bool = False):
        """
        Backprop from this tensor. Typically this should be a scalar (shape == ()),
        otherwise supply an initial grad with the same shape as self.data.
        """
        if not self.requires_grad:
            return  # nothing to do

        if grad is None:
            if self.data.shape == ():
                grad = np.ones_like(self.data)
            else:
                raise ValueError("backward() called on non-scalar tensor; provide grad with matching shape.")

        # grad_map accumulates gradients for tensors (for leaves) and for node outputs
        grad_map: Dict[Any, np.ndarray] = {}

        def add_grad(key: Any, g: np.ndarray):
            if key in grad_map:
                grad_map[key] = grad_map[key] + g
            else:
                grad_map[key] = g

        # Build reverse-postorder over BackwardNode graph starting from self
        # We traverse via grad_fn graph (execution graph for backward)
        visited_nodes = set()
        post_nodes: List[BackwardNode] = []

        def visit_tensor(t: Tensor):
            """From a tensor, go to its grad_fn if any."""
            if t.grad_fn is not None:
                visit_node(t.grad_fn)

        def visit_node(n: "BackwardNode"):
            if n in visited_nodes:
                return
            visited_nodes.add(n)
            for p in n.parents:
                if isinstance(p, Tensor) and p.grad_fn is not None:
                    visit_node(p.grad_fn)
            post_nodes.append(n)

        visit_tensor(self)

        # Seed: gradient for the output tensor (the one we called backward on)
        add_grad(self, grad)

        # Iterate reverse-postorder (topological) forward (i.e., from inputs to output) requires reversed list
        # but we appended nodes in post-order; reverse to get reverse-postorder
        for node in reversed(post_nodes):
            # total grad for this node's *output tensor*
            out_tensor = node.output
            out_grad = grad_map.get(out_tensor, None)
            if out_grad is None:
                # No gradient flows to this node; skip
                continue

            # Compute input grads once
            in_grads = node.backward(out_grad)

            # Accumulate to parents
            for parent, g in zip(node.parents, in_grads):
                if g is None:
                    continue
                if isinstance(parent, Tensor):
                    # Route 1: if parent has a grad_fn, its gradient accumulates to the output of that node
                    if parent.grad_fn is not None:
                        add_grad(parent, g)
                    # Route 2: if parent is a leaf that requires grad, write into leaf.grad
                    if parent.is_leaf and parent.requires_grad:
                        if parent.grad is None:
                            parent.grad = g.copy()
                        else:
                            parent.grad = parent.grad + g

        if not retain_graph:
            # Drop references so Python can GC the graph
            for node in post_nodes:
                node.clear_saved_tensors()
                node.output.grad_fn = None

    # -----------------------
    # Operator overloading API
    # -----------------------

    # add
    def __add__(self, other: "Tensor|float|int") -> "Tensor":
        return add(self, other)

    def __radd__(self, other: "Tensor|float|int") -> "Tensor":
        return add(other, self)

    # sub
    def __sub__(self, other: "Tensor|float|int") -> "Tensor":
        return add(self, mul_const(other, -1.0) if not isinstance(other, Tensor) else (-1.0) * other)

    def __rsub__(self, other: "Tensor|float|int") -> "Tensor":
        return add(other, (-1.0) * self)

    # mul
    def __mul__(self, other: "Tensor|float|int") -> "Tensor":
        return mul(self, other)

    def __rmul__(self, other: "Tensor|float|int") -> "Tensor":
        return mul(other, self)

    # truediv
    def __truediv__(self, other: "Tensor|float|int") -> "Tensor":
        return div(self, other)

    def __rtruediv__(self, other: "Tensor|float|int") -> "Tensor":
        return div(other, self)

    # matmul
    def __matmul__(self, other: "Tensor") -> "Tensor":
        return matmul(self, other)

    # utility creators
    @property
    def shape(self):
        return self.data.shape

    def sum(self, axis: Optional[int | tuple[int, ...]] = None, keepdims: bool = False) -> "Tensor":
        return sum_op(self, axis=axis, keepdims=keepdims)
# ----------------------------
# Primitive Ops (forward + backward)
# ----------------------------

def _ensure_tuple_axis(axis, ndim):
    if axis is None:
        return None
    if isinstance(axis, int):
        axis = (axis,)
    # normalize negative axes
    return tuple(sorted(a % ndim for a in axis))

def sum_op(a: Tensor, axis: Optional[int | tuple[int, ...]] = None, keepdims: bool = False) -> Tensor:
    a = as_tensor(a)
    axes = _ensure_tuple_axis(axis, a.data.ndim)
    out_data = a.data.sum(axis=axes, keepdims=keepdims)
    out = Tensor(out_data, requires_grad=a.requires_grad)
    if out.requires_grad:
        node = BackwardNode([a], out)
        # Save info for backward
        node.save_for_backward(a.data.shape, axes, keepdims)
        def _bw(g: np.ndarray):
            in_shape, axes_saved, keep = node.saved_tensors
            # reshape g to be broadcastable to in_shape
            if axes_saved is None:
                # reduced all elements to scalar/keepdims
                g_exp = g
                if not keep:
                    # g is scalar; expand to full shape via ones_like
                    g_exp = np.ones(in_shape, dtype=g.dtype) * g
                else:
                    # already same ndim
                    g_exp = np.ones(in_shape, dtype=g.dtype) * g
            else:
                # need to insert singleton dims when keepdims=False
                g_reshaped = g
                if not keep:
                    # build shape with 1s on reduced axes
                    shape = list(in_shape)
                    for i in range(len(shape)):
                        if i in axes_saved:
                            pass
                    # Simpler approach: rely on numpy broadcasting by using np.ones(in_shape)*g
                    g_exp = np.ones(in_shape, dtype=g.dtype) * g
                else:
                    # keepdims=True ensures shapes align for broadcasting directly
                    g_exp = np.ones(in_shape, dtype=g.dtype) * g
            return [g_exp]
        node.backward = _bw
        out.grad_fn = node
    return out


class BackwardNode:
    """
    A reverse-mode node that knows:
      - parents: input Tensors to the forward op
      - output: the output Tensor of the forward op (this node lives on output.grad_fn)
      - backward(out_grad) -> list[np.ndarray]: computes gradients wrt parents
    """
    def __init__(self, parents: List[Tensor], output: Tensor):
        self.parents: List[Tensor] = parents
        self.output: Tensor = output
        self._saved: Tuple[Any, ...] = ()

    def save_for_backward(self, *xs: Any):
        self._saved = xs

    @property
    def saved_tensors(self) -> Tuple[Any, ...]:
        return self._saved

    def clear_saved_tensors(self):
        self._saved = ()

    # To be set per-op
    def backward(self, out_grad: np.ndarray) -> List[Optional[np.ndarray]]:
        raise NotImplementedError


# ----------------------------
# Helper: wrap constants
# ----------------------------

def as_tensor(x: Tensor | float | int | np.ndarray, *, requires_grad: Optional[bool] = None) -> Tensor:
    if isinstance(x, Tensor):
        return x
    # Constants never require grad unless explicitly asked (we default to False)
    return Tensor(np.array(x, dtype=float), requires_grad=(requires_grad is True))


def mul_const(x: Tensor | float | int, c: float) -> Tensor:
    x = as_tensor(x)
    return mul(x, c)


# ----------------------------
# Primitive Ops (forward + backward)
# ----------------------------

def add(a: Tensor | float | int, b: Tensor | float | int) -> Tensor:
    a, b = as_tensor(a), as_tensor(b)
    out = Tensor(a.data + b.data, requires_grad=(a.requires_grad or b.requires_grad))
    if out.requires_grad:
        node = BackwardNode([a, b], out)
        def _bw(g: np.ndarray):
            # d/dA (A+B)=1, d/dB (A+B)=1
            return [g, g]
        node.backward = _bw
        out.grad_fn = node
    return out


def mul(a: Tensor | float | int, b: Tensor | float | int) -> Tensor:
    a, b = as_tensor(a), as_tensor(b)
    out = Tensor(a.data * b.data, requires_grad=(a.requires_grad or b.requires_grad))
    if out.requires_grad:
        node = BackwardNode([a, b], out)
        node.save_for_backward(a.data, b.data)
        def _bw(g: np.ndarray):
            A, B = node.saved_tensors
            gA = g * B if a.requires_grad else None
            gB = g * A if b.requires_grad else None
            return [gA, gB]
        node.backward = _bw
        out.grad_fn = node
    return out


def div(a: Tensor | float | int, b: Tensor | float | int) -> Tensor:
    a, b = as_tensor(a), as_tensor(b)
    out = Tensor(a.data / b.data, requires_grad=(a.requires_grad or b.requires_grad))
    if out.requires_grad:
        node = BackwardNode([a, b], out)
        node.save_for_backward(a.data, b.data)
        def _bw(g: np.ndarray):
            A, B = node.saved_tensors
            gA = g / B if a.requires_grad else None
            gB = (-g * A) / (B * B) if b.requires_grad else None
            return [gA, gB]
        node.backward = _bw
        out.grad_fn = node
    return out


def matmul(a: Tensor, b: Tensor, *, trans_A: bool = False, trans_B: bool = False) -> Tensor:
    a, b = as_tensor(a), as_tensor(b)
    A = a.data.T if trans_A else a.data
    B = b.data.T if trans_B else b.data
    out = Tensor(A @ B, requires_grad=(a.requires_grad or b.requires_grad))
    if out.requires_grad:
        node = BackwardNode([a, b], out)
        node.save_for_backward(a.data, b.data, trans_A, trans_B)
        def _bw(g: np.ndarray):
            A0, B0, tA, tB = node.saved_tensors
            # Effective A,B as used in forward
            A_eff = A0.T if tA else A0
            B_eff = B0.T if tB else B0

            # Base gradients (for effective A_eff, B_eff used in forward):
            # dA_eff = g @ B_eff.T
            # dB_eff = A_eff.T @ g
            gA = (g @ B_eff.T) if a.requires_grad else None
            gB = (A_eff.T @ g)  if b.requires_grad else None

            # Map back to original A0/B0 if transposes were used in forward.
            # If A_eff = A0.T, then dA0 = (dA_eff).T
            if a.requires_grad and tA:
                gA = gA.T
            # If B_eff = B0.T, then dB0 = (dB_eff).T
            if b.requires_grad and tB:
                gB = gB.T

            return [gA, gB]
        node.backward = _bw
        out.grad_fn = node
    return out


# Constant variants (match your original API semantically)
def add_by_const(a: Tensor, c: float) -> Tensor:
    return add(a, as_tensor(c, requires_grad=False))

def mul_by_const(a: Tensor, c: float) -> Tensor:
    return mul(a, as_tensor(c, requires_grad=False))

def div_by_const(a: Tensor, c: float) -> Tensor:
    return div(a, as_tensor(c, requires_grad=False))


# Utility ops
def zeros_like(a: Tensor) -> Tensor:
    return Tensor(np.zeros_like(as_tensor(a).data), requires_grad=False)

def ones_like(a: Tensor) -> Tensor:
    return Tensor(np.ones_like(as_tensor(a).data), requires_grad=False)


# ----------------------------
# Minimal quick tests
# ----------------------------
if __name__ == "__main__":
    # y = (A x)^T @ (x / c)  -> scalar
    rng = np.random.default_rng(0)
    x = Tensor(rng.standard_normal((3, 1)), requires_grad=True, name="x")
    A = Tensor(rng.standard_normal((3, 3)), requires_grad=True, name="A")
    c = 2.0
    k = 3.0

    # y = (A x)^T @ (x / c)  -> scalar
    y = matmul(matmul(A, x), (x / c), trans_A=True) + k
    y = y.sum()  # ensure scalar
    print("y:", y.data)

    y.backward()  # d y
    print("x.grad shape:", x.grad.shape if x.grad is not None else None)
    print("A.grad shape:", A.grad.shape if A.grad is not None else None)