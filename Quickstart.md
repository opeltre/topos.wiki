# Fields and Domains 

In topos, index ranges are represented by instances of the `Domain` base class, 
which may be thought of as a type of admissible keys. 

The `Field` [functor](https://wikipedia.org/wiki/functor_(functional_programming))
then assigns to any domain $D$ to the tensor type `Field(D)` representing the algebra 
$\mathbb{R}^D$ of functions on $D$.

Internally, `Field(D)` instances simply hold a 1D-torch vector of length `D.size`. 
A field instance can be created from any numerical data of the appropriate size, 
by calling `x = Field(D)(data)` or the equivalent form `x = D.field(data)`.
Domains also provide common constructors such as `D.zeros(), D.ones(), D.randn()`...

```py
""" Field and Domain instances """
from topos import Domain, Field


#--- Domain with keys [0, ..., n-1]
n = 12
Dn = Domain(n)

#--- Field creation 
a, b = Dn.randn(), Dn.ones()

#--- Field type holding tensors of shape [n] ---
Rn = Field(Dn)  

#--- Wrap/unwrap torch tensors ---
v  = Rn(torch.zeros([n]))
isinstance(v.data, torch.Tensor) == True
```
Given an index map $\varphi : D \to D'$, the 
_pullback_ $\varphi^* : \mathbb{R}^{D'} \to \mathbb{R}^D$ corresponds to tensor reindexing, 
i.e. $\varphi^*v{\tt [i]}  = v{\tt [\varphi(i)]}$. Such operations are cached as sparse torch matrices by topos, 
computed most efficiently when the index map $\varphi$ is able to map batches of indices (see `Field.cofmap`).

The purpose of `topos` is to describe functions over structured sets of keys. These domains are generally thought of as 
[sheaves](https://wikipedia.org/wiki/sheaves) of finite sets over a discrete base. 

# Sheaves and Functors

A `Sheaf` instance encodes a mapping $F : K \to {\tt Shape}$ from domain keys to tensor shapes
(for scalar coefficients, F returns the constant shape `[1]`). 
For every ${\tt a} \in K$, the shape $F({\tt a})$ describes a finite set of indices.

The simplest (yet less efficient) examples of `Sheaf` instances can be constructed by 
providing a dictionnary of shapes to the constructor: 

```py
>>> F = topos.Sheaf({"0": [2], "1": [2], "0-1": [2, 2]})
>>> F.range()
Field F :  0 :        [0, 1]
           1 :        [2, 3]
           0-1 :        [[4, 5],
                         [6, 7]]
```

Apart from caching a dictionnary from keys to 1D index ranges, the `Sheaf` base class does not really compute anything more useful, 
because it does not assume any kind topological relationship between domain keys. 

The following alternative form of its constructor is however important to understand how all of its subclasses behave. 
It provides the set of keys $K$ (called the _base_) separately from the `functor` argument $F$ (here a lambda expression from keys to shapes). 

```py 
>>> K = ["0", "1", "0-1"]
>>> F = topos.Sheaf(K, lambda s : [2] * len(s.split("-")))
>>> F.size == 8
True
```
In the above examples, the sheaf $F$ describes the single and joint microstates 
$\sigma_{\tt a}$ of a pair of binary variables, for ${\tt a} \subseteq \lbrace 0, 1 \rbrace$.
There however lacks the mapping from $F_{01} \to F_0$ and $F_{01} \to F_1$, projecting pair states $\sigma_{01} = (\sigma_0, \sigma_1)$ 
to individual states $\sigma_0$ and $\sigma_1$ (see `topos.FreeFunctor`). 

# Graphs, Hypergraphs and Complexes

Most of the interesting `Domain` instances are _graded_, i.e. they hold a list `G.grades = [G[0], G[1], ..., G[D]]` of `Sheaf` instances.

In particular, this is the case of graphs and hypergraphs which store their keys as a list of 2D `torch.longTensor` elements, of increasing last dimension (the degree of the hyperedge ${\tt[i_0, \dots, i_n]}$).

```py
""" Markov chain graph """ 

>>> V = torch.arange(12)
>>> E = torch.stack([V[:-1], V[:-1] + 1], dim=1)
>>> G = topos.Graph([V, E])
>>> G[0].size, G[1].size
12, 11
```

