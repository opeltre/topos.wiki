# Fields and Domains 

Index ranges are represented by topos instances subclassing the `Domain` base class. 

The `Field` functor then maps a domain `D` to the tensor type `Field(D)`, which wraps (batched) 1D-torch vectors of length `D.size`.

```py
""" Field and Domain instances """
from topos import Domain, Field

#--- Domain with keys [0, ..., n-1]
D = Domain(list(range(n)))

#--- Field type holding tensors of shape [n] ---
Field_D = Field(D)  

#--- Wrap/unwrap torch tensors ---
x  = Field_D(torch.zeros([n]))
isinstance(x.data, torch.Tensor) == True
```
A field instance `x = D.field(data)` can be created from any numerical data of the appropriate size. Note that `D` also provides with common fields constructors such as `D.zeros(), D.ones(), D.randn()`, etc.
