from micrograd.engine import Value
from micrograd.nn import Neuron, Layer, MLP
from graphviz import Digraph

import random
import numpy as np

def trace(root):
    nodes, edges = set(), set()
    def build(v):
        if v not in nodes:
            nodes.add(v)
            for child in v._prev:
                edges.add((child, v))
                build(child)
    build(root)
    return nodes, edges

def draw_dot(root, format='svg', rankdir='LR'):
    """
    format: png | svg | ...
    rankdir: TB (top to bottom graph) | LR (left to right)
    """
    assert rankdir in ['LR', 'TB']
    nodes, edges = trace(root)
    dot = Digraph(format=format, graph_attr={'rankdir': rankdir}) #, node_attr={'rankdir': 'TB'})
    
    for n in nodes:
        dot.node(name=str(id(n)), label = "{ data %.4f | grad %.4f }" % (n.data, n.grad), shape='record')
        if n._op:
            dot.node(name=str(id(n)) + n._op, label=n._op)
            dot.edge(str(id(n)) + n._op, str(id(n)))
    
    for n1, n2 in edges:
        dot.edge(str(id(n1)), str(id(n2)) + n2._op)
    
    return dot

# x = Value(1.0)
# y = (x * 2 + 1).relu()
# y.backward()
# draw_dot(y).view()

# n1 = Neuron(3)
# nv1 = sum(n1.parameters())
# nv1.backward()
# print(n1, n1.parameters())


# l1 = Layer(3, 2, nonlin=False)
# lv1 = sum(l1([1.0, 2.0, 3.0]))
# lv1.backward()
# draw_dot(lv1).view()
# print(l1.parameters())

m1 = MLP(3, [2, 1])
v = m1([1.1, 2.2, 3.3])
print('v:', v)
v.backward()
for p in m1.parameters():
    p.data += -0.01 * p.grad
v2 = m1([1.1, 2.2, 3.3])
print('v2:', v2)
for p in m1.parameters():
    p.grad = 0
v2.backward()
draw_dot(v2).view()


