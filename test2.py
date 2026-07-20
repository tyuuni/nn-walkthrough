import torch
import torch.nn.functional as F
from micrograd.engine import Value
from micrograd.nn import Neuron, Layer, MLP
from graphviz import Digraph

words = open('names.txt', 'r').read().splitlines()
print(len(words))
print(words[:10])

chars = sorted(list(set(''.join(words))))
print(chars)
stoi = {s:i+1 for i,s in enumerate(chars)}
stoi['.'] = 0
print(stoi)
itos = {i:s for s,i in stoi.items()}

block_size = 3
X, Y = [], []
for w in words[:5]:
    context = [0] * block_size
    print(w, context)
    for ch in w + '.':
        ix = stoi[ch]
        X.append(context)
        Y.append(ix)
        print(''.join(itos[i] for i in context), '---->', itos[ix])
        context = context[1:] + [ix]
X = torch.tensor(X)
Y = torch.tensor(Y)
print("X.shape:", X.shape, "Y.shape:", Y.shape)
print(X, Y)

C = torch.randn((27, 2))
print("C.shape:", C.shape)

a = F.one_hot(torch.tensor(5), num_classes=27).float()
print(a.shape)
# print(a @ C)
emb = C[X]
print(emb.view(-1, 6).shape)

print(torch.randn(1000).shape)