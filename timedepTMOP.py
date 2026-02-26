from tmopmesh import TMOPMesh
from tmopmetrics import *
from shape_functions import *
from voromeshutils import *

from functools import partial
from math import sqrt
from soap import SOAP

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
import matplotlib
plt.ion()
torch.set_default_dtype(torch.float64)

## TODO: matplotlib params (font, colors, etc.)
palette286 = ListedColormap(
    ["#00939b",     # peacock_blue
     "#3d456a",     # violet_blue
     "#ac5225",     # burnt_sienna
     "#fbb317"],    # orange_yellow
    name = "palette286"
)
palette286_cont = LinearSegmentedColormap.from_list(
    "palette286_cont",
    palette286.colors,
    N=256,
)
matplotlib.rcParams['axes.prop_cycle'] = matplotlib.cycler(color=palette286.colors) 
matplotlib.rcParams['font.family'] = 'New Computer Modern'
matplotlib.rcParams['font.size'] = 18

# generate CVT of unit square
seeds, nodes, elements = compute_cvt(
    n_seeds=200,
    n_iters=60,
    seed=None
)

# save original mesh, extract masks and create TMOP mesh with original nodes
original_nodes = torch.tensor(nodes)

bd_mask = (original_nodes[:,1] < 1e-6) | \
          (torch.abs(original_nodes[:,1] - 1) < 1e-6) | \
          (original_nodes[:,0] < 1e-6) | \
          (torch.abs(original_nodes[:,0] - 1) < 1e-6)

all_ids = torch.arange(original_nodes.shape[0])
bd_ids = all_ids[bd_mask]
int_ids = all_ids[~bd_mask]

tmesh = TMOPMesh(
    boundary_points=original_nodes[bd_ids],
    interior_points=original_nodes[int_ids],
    boundary_ids=bd_ids,
    interior_ids=int_ids,
    elements = elements,
    basis_functions=stable_mean_value_coordinates,
    regular_reference = True,
    n_sample_points = 50, 
    tmop_metric = partial(mu_66,gamma = 0.6),
    untangle = True,
)

tmesh.W = sqrt(1./tmesh.n_elements) * \
            torch.tensor([[1.,0],
                          [0,1.]])

## TODO: implement
## TIME STEPPING STUFF HERE
top_mask = (torch.abs(original_nodes[:,1] - 1) < 1e-6)

fig, ax = plt.subplots(figsize = (7,7))

a_max = 0.5
t_final = 1.
ntimesteps = 100
for t in torch.linspace(0,t_final,ntimesteps):
    print()
    print(f"\x1b[38;2;251;179;23m{t =: .2f}\x1b[0m", end="\n")

    a = a_max * torch.sin(torch.pi * t)
    deformed_nodes = original_nodes.clone()
    xx = deformed_nodes[top_mask][:,0]
    deformed_nodes[top_mask,1] = original_nodes[top_mask,1] + a*xx*(xx-1)*4

    tmesh.bd_pts = deformed_nodes[bd_ids]

    optim = torch.optim.Adam(tmesh.parameters(),lr=1e-4)

    try:
        tmesh.optimise(optim, 1000)
    except KeyboardInterrupt:
        print()
        print("Optimisation interrupted by user.")
        break
    except Exception as err:
        print(f"Unexpected exception: {err}.")
        raise err

    with torch.no_grad():
        ax.clear()
        ax.axis(False)
        plot_mesh(tmesh.pts, tmesh.elements, ax = ax, fill_kwargs={'facecolor':'none', 'edgecolor':'k'})
        fig.canvas.draw()
        fig.canvas.flush_events()
        fig.savefig(f"./parabolic_boundary/timestep_{t:.2f}.png",dpi=300)
        plt.pause(0.001)
        # ax.scatter(*tmesh.bd_pts.T,marker='.')
        # ax.scatter(*tmesh.int_pts.T,marker='.')

plt.close()
