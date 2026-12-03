"""Render the shared conditional PINO and its physics-loss path at paper width."""
import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle
from matplotlib.textpath import TextToPath
import numpy as np

from scripts.render_pino_derivative_comparisons import publication_style

ROOT = Path(__file__).resolve().parents[1]


class Schematic:
    """Use physical millimetres for geometry and typographic points for labels."""

    def __init__(self, ax, palette, notation):
        self.ax = ax
        self.palette = {**palette, "white": "#FFFFFF"}
        self.route_count = 0
        self.sheets = notation["sheets"]
        self.subscripts = notation["subscripts"]

    def text(self, x, y, label, *, size=6, color="ink", align="center"):
        return self.ax.text(x, y, label, fontsize=size, color=self.palette[color],
                            va="center", ha=align, zorder=8)

    def rect(self, x, y, w, h, edge, face="white", *, radius=0, lw=.6, dashed=False, z=3):
        style = dict(edgecolor=self.palette[edge], facecolor=self.palette[face], linewidth=lw,
                     linestyle=(0, (2.7, 2.2)) if dashed else "-", zorder=z)
        if radius:
            patch = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}", **style)
        else:
            patch = Rectangle((x, y), w, h, **style)
        self.ax.add_patch(patch)
        return patch

    def dot(self, x, y, r, fill, edge=None, lw=.45):
        self.ax.add_patch(Circle((x, y), r, facecolor=self.palette[fill],
                                 edgecolor=self.palette[edge or fill], linewidth=lw,
                                 zorder=6))

    def line(self, points, *, color="wire", lw=.6, dashed=False, z=4):
        self.ax.plot(*np.asarray(points).T, color=self.palette[color], lw=lw,
                     ls=(0, (2, 1.8)) if dashed else "-", solid_capstyle="round",
                     solid_joinstyle="round", zorder=z)

    def arrow(self, start, end, *, color="wire", name=None):
        """Draw one editable straight connector between two physical ports."""
        a, b = np.array(start, float), np.array(end, float)
        length = np.linalg.norm(b-a)
        if length <= 1.30:
            raise ValueError(f"Not enough space for arrowhead from {start} to {end}")
        unit = (b-a)/length
        side = np.array([-unit[1], unit[0]])
        base = b - 1.30 * unit
        self.route_count += 1
        route = f"route-{name}" if name else f"route-{self.route_count:02d}"
        shaft, = self.ax.plot([a[0], base[0]], [a[1], base[1]], color=self.palette[color],
                              lw=.64, solid_capstyle="round", zorder=4, gid=route+"-shaft")
        head = Polygon([b, base+.48*side, base-.48*side], closed=True,
                       facecolor=shaft.get_color(), edgecolor="none", zorder=5, gid=route+"-head")
        self.ax.add_patch(head)

    def group(self, x, y, w, h, label, hue):
        self.rect(x, y, w, h, hue+"_line", radius=1.4, lw=.62, dashed=True, z=0)
        self.text(x+2.0, y+2.9, label, size=7, color=hue, align="left")

    def stack(self, x, y, w, h, hue, block, label=None, *, white_front=False):
        """Attach the depth to the lower-right corner of each front sheet."""
        for k in reversed(range(self.sheets)):
            face = "white" if white_front and k == 0 else hue+"_fill"
            sheet = self.rect(x+.85*k, y-.8*k, w, h, hue+"_line", face, radius=.65, lw=.55)
            sheet.set_gid(f"{block}-sheet-{k+1}")
        if label is not None:
            self.text(x+1.05, y+1.65, label, size=5.65, color=hue, align="left")
        # Keep both parts editable and the smaller subscript legible at print size.
        right, bottom = x+w, y+h
        suffix = self.subscripts[block]
        subscript_size = 5.4
        width_pt, _, _ = TextToPath().get_text_width_height_descent(
            suffix, FontProperties(size=subscript_size), ismath=False)
        prefix = self.text(right-.87-width_pt*25.4/72, bottom-2.22, "× N",
                           size=6.1, color=hue, align="right")
        prefix.set_gid(f"{block}-depth-prefix")
        subscript = self.text(right-.80, bottom-1.55, suffix,
                              size=subscript_size, color=hue, align="right")
        subscript.set_gid(f"{block}-depth")

    def tiles(self, x, y, hue, *, n=4, w=2.6, h=3.5):
        for i in range(n):
            self.rect(x+i*(w+.45), y, w, h, hue+"_line", hue+"_fill", lw=.52)


def field(d, x, y, w, h, *, tiled):
    """Draw a prescribed scalar field, split into patches or masked by a hole geometry."""
    yy, xx = np.mgrid[0:1:150j, 0:1:240j]
    if tiled:
        z = np.sin(6*xx+2*np.cos(4*yy)) + .85*np.cos(6.7*yy-2.1*xx)
    else:
        z = np.sin(8.6*xx+3.3*yy+1.2*np.sin(6*yy)) + .83*np.cos(9.4*yy-4.4*xx+.65)
    cmap = LinearSegmentedColormap.from_list("phase_schematic",
        [d.palette["field_cold"], "#A9C5D6", "#FCF9EE", "#E4AA8B", d.palette["field_warm"]])
    d.ax.imshow(np.tanh(1.35*z), cmap=cmap, vmin=-1, vmax=1,
                extent=(x, x+w, y+h, y), interpolation="bilinear", zorder=3, aspect="auto")
    # The frame is unfilled so that the scientific field stays visible beneath it.
    d.ax.add_patch(Rectangle((x,y), w,h, fill=False, edgecolor=d.palette["muted"], lw=.48,zorder=5))
    if tiled:
        for fraction in (.25,.5,.75):
            d.line([(x+fraction*w,y),(x+fraction*w,y+h)],color="white",lw=.9)
        for fraction in (1/3,2/3):
            d.line([(x,y+fraction*h),(x+w,y+fraction*h)],color="white",lw=.9)
    else:
        for fx,fy,fr in ((.30,.33,.14),(.69,.65,.17)):
            d.dot(x+fx*w,y+fy*h,fr*h,"white","muted",.48)


def sampled_domain(d, x, y, w, h):
    d.rect(x,y,w,h,"blue_line","blue_fill",lw=.5)
    holes = [(x+.30*w,y+.33*h,.14*h), (x+.69*w,y+.65*h,.17*h)]
    rng = np.random.default_rng(128)
    for row in range(4):
        for col in range(7):
            px = x+(col+.52+rng.uniform(-.23,.23))*w/7
            py = y+(row+.53+rng.uniform(-.19,.19))*h/4
            if all(np.hypot(px-cx,py-cy)>r+.45 for cx,cy,r in holes):
                d.dot(px,py,.23,"blue")
    for cx,cy,r in holes:
        d.dot(cx,cy,r,"white","teal",.48)
        for angle in np.arange(7)*2*np.pi/7:
            d.dot(cx+r*np.cos(angle),cy+r*np.sin(angle),.22,"teal")
    for xx in np.linspace(x+.5,x+w-.5,8):
        d.dot(xx,y,.21,"teal")
        d.dot(xx,y+h,.21,"teal")


def state_symbol(d, x, y, index, name):
    d.text(x,y,"h",size=6.1,align="right").set_gid(name)
    if index == "Nc":
        d.text(x+.08,y+.60,"N",size=5.6,align="left")
        d.text(x+1.55,y+1.13,"c",size=5.4,align="left")
    else:
        d.text(x+.08,y+.62,index,size=5.4,align="left")


def stencil(d, x, y):
    theta=np.linspace(.22,2*np.pi+.22,7)[:-1]
    neighbors=np.array([x+2.8*np.cos(theta), y+2.1*np.sin(theta)]).T
    ring = np.linspace(0, 2*np.pi, 70)
    d.line(np.column_stack([x+3.5*np.cos(ring), y+2.65*np.sin(ring)]),
           color="blue_line", lw=.35, dashed=True)
    for px,py in neighbors:
        d.line([(x,y),(px,py)],color="blue_line",lw=.47)
        d.dot(px,py,.35,"blue_fill","blue_line",.42)
    d.dot(x,y,.5,"blue")


def tangent(d, x, y):
    xx=np.linspace(-3,3,40)
    d.line(list(zip(x+xx, y-1.50*np.tanh(.68*xx))), color="green",lw=.65)
    d.line([(x-1.8,y+1.8),(x+1.8,y-1.8)],color="green_line",lw=.45)
    d.dot(x,y,.4,"green")


def physics_column(d, row_y, row_height):
    """Follow the predicted field through its two derivative paths and training loss."""
    d.group(147.5, row_y, 31.5, row_height, "Physics training", "purple")
    field(d, 155.375, 9.01, 15.75, 7.98, tiled=False)
    d.text(163.25, 19.25, "u(x, t)", size=5.85)

    # Two independent field reads meet again at the case-specific residual.
    for cx, width, source_x, residual_x, label, hue, glyph in [
        (155.50, 13.25, 158.95, 160.0, "Time JVP", "green", tangent),
        (170.65, 14.30, 167.55, 166.5, "Nonlocal stencil", "blue", stencil),
    ]:
        d.arrow((source_x, 17.17), (cx, 21.95))
        d.rect(cx-width/2, 22.15, width, 9.80, hue+"_line", hue+"_fill", radius=.65, lw=.55)
        glyph(d, cx, 25.35)
        d.text(cx, 29.90, label, size=5.5)
        d.arrow((cx, 32.15), (residual_x, 35.75))

    d.rect(154.85, 35.95, 16.8, 4.85, "purple_line", "purple_fill", radius=.65)
    d.text(163.25, 38.375, "PDE residual", size=5.8, color="purple")
    d.arrow((163.25, 41.0), (163.25, 44.10))
    d.text(174.6, 41.55, "IC / BC", size=5.4, color="muted")
    d.arrow((172.3, 42.50), (169.25, 44.10))

    d.rect(154.5, 44.3, 17.5, 5.1, "red", "red_fill", radius=.65)
    for i, height in enumerate((1.35, 2.50, 1.80)):
        d.rect(155.7+i*1.05, 48.05-height, .8, height, "red", "red", lw=.15)
    d.text(165.1, 46.85, "Physics loss", size=5.65, color="red")


def compose(d):
    row_y, row_height = 1.3, 50.0
    d.group(1.0, row_y, 48.0, 21.55, "Regular geometry encoder", "blue")
    d.group(1.0, 24.55, 48.0, 26.75, "Parametric geometry encoder", "blue")
    d.group(51.5,row_y,59.0,row_height,"Spatial decoder","amber")
    d.group(113.0,row_y,32.0,row_height,"Time decoder","green")
    physics_column(d, row_y, row_height)

    patch_y, boundary_y, bulk_y = 17.1, 32.8, 42.0
    read_x, read_width = 60.1, 18.0
    caption_y = 9.5
    field(d, 3.55, patch_y-3.40, 11.25, 6.80, tiled=True)
    d.text(9.175, caption_y, "Input field", size=5.5)
    d.arrow((15.05,patch_y),(17.7,patch_y))
    d.tiles(18.05, patch_y-1.65, "blue", w=1.90, h=3.30)
    d.text(22.5, caption_y, "Patch tokens", size=5.5)
    d.arrow((27.3,patch_y),(32.10,patch_y))
    d.stack(32.35, patch_y-3.85, 11.5, 7.15, "blue", "patch_self_attention", "Self-attn")
    d.arrow((45.82,patch_y),(read_x-.20,patch_y))
    d.text(54.1,patch_y-1.65,"K, V",size=5.4,color="muted")

    sampled_domain(d, 3.55, 34.60, 10.7, 8.2)
    for cy, source_y, label, hue, block in [
        (boundary_y, 36.5, "Boundary MLP", "green", "boundary_lift"),
        (bulk_y, 40.9, "Bulk MLP", "blue", "bulk_lift"),
    ]:
        d.arrow((14.48,source_y),(17.55,cy),color=hue)
        d.stack(17.8, cy-1.75, 15.2, 6.45, hue, block, label)
        d.arrow((34.9,cy),(37.3,cy),color=hue)
        d.tiles(37.55, cy-1.25, hue, w=1.75, h=2.5)
        d.arrow((46.17,cy),(read_x-.20,cy),color=hue)
        d.text(54.1,cy-1.65,"K, V",size=5.4,color=hue)

    # Show a complete spatial layer once. The incoming context selects a read,
    # and the common query port serves either geometry.
    layer_x, layer_y, layer_w, layer_h = 57.85, 13.15, 39.75, 35.25
    d.stack(layer_x,layer_y,layer_w,layer_h,"amber","spatial_layer",white_front=True)
    lift_y, query_x = 7.85, 88.7
    d.text(58.6,lift_y,"x",size=6.2)
    d.arrow((59.7,lift_y),(62.0,lift_y))
    lift = d.rect(62.2,lift_y-2.05,18.4,4.1,"amber_line","amber_fill",radius=.65)
    lift.set_gid("spatial-lift-box")
    d.text(71.4,lift_y,"Fourier + Linear",size=5.6,color="amber")
    d.arrow((80.8,lift_y),(query_x-1.55,lift_y),name="lift-h0")
    state_symbol(d,query_x,lift_y,"0","state-initial")
    d.arrow((query_x,lift_y+1.4),(query_x,layer_y-.14),color="amber",name="layer-query")
    d.text(query_x+2.25,lift_y+2.18,"Q",size=5.5,color="amber")

    update_y = patch_y
    patch_read = d.rect(read_x,patch_y-2.25,read_width,4.5,"amber_line","amber_fill",radius=.65)
    patch_read.set_gid("patch-read-box")
    d.text(read_x+read_width/2,patch_y,"Patch cross-attn",size=5.55,color="amber")
    d.text(read_x+read_width/2,(patch_y+boundary_y)/2,"or",size=5.5,color="muted")

    point_y = (boundary_y+bulk_y)/2
    point_read = d.rect(read_x,boundary_y-1.8,read_width,bulk_y-boundary_y+3.6,
                        "amber_line","amber_fill",radius=.65)
    point_read.set_gid("point-read-box")
    d.text(read_x+read_width/2,point_y,"Point cross-attn",size=5.55,color="amber")
    mean_x, mean_w = 85.5, 8.4
    mean = d.rect(mean_x,point_y-2.35,mean_w,4.7,"amber_line","amber_fill",radius=.65)
    mean.set_gid("point-mean-box")
    d.text(mean_x+mean_w/2,point_y,"Mean",size=5.75,color="amber")
    for start_y, offset, hue, name in [(boundary_y,-1.2,"green","boundary-mean"),
                                        (bulk_y,1.2,"blue","bulk-mean")]:
        d.arrow((read_x+read_width+.15,start_y),(mean_x-.15,point_y+offset),color=hue,name=name)

    update_x, update_w = 84.4, 10.6
    update = d.rect(update_x,update_y-2.35,update_w,4.7,"amber_line","amber_fill",radius=.65)
    update.set_gid("spatial-update-box")
    d.text(update_x+update_w/2,update_y,"Update",size=5.75,color="amber")
    d.arrow((read_x+read_width+.15,patch_y),(update_x-.18,update_y),name="patch-update")
    d.arrow((mean_x+mean_w/2,point_y-2.52),(update_x+update_w/2,update_y+2.52),name="mean-update")

    # Advance down one column of layer states, then exit to the time decoder.
    # In the one-layer patch case the first state is already the final state.
    state_x = 104.1
    dots_y, final_y = 24.15, 31.2
    d.arrow((update_x+update_w+.18,update_y),(state_x-1.42,update_y),name="layer-output")
    state_symbol(d,state_x,update_y,"1","state-first")
    d.arrow((state_x,update_y+1.70),(state_x,dots_y-1.43),name="state-continuation")
    dots = d.text(state_x,dots_y,"···",size=6.25)
    dots.set_rotation(90)
    dots.set_gid("state-ellipsis")
    d.arrow((state_x,dots_y+1.43),(state_x,final_y-1.35),name="state-final")
    state_symbol(d,state_x,final_y,"Nc","state-final")

    # Keep the repeated hidden operations on the spatial input axis. Time
    # coefficients enter their gates from below and the output head sits above.
    film_y = 24.95
    d.stack(113.95,film_y-3.55,28.1,10.1,"green","film_decoder",white_front=True)
    d.text(115.05,16.55,"FiLM layer",size=5.75,color="green",align="left")
    time_input = d.rect(115.05,film_y-1.85,7.0,3.7,"green_line","green_fill",radius=.55)
    time_input.set_gid("time-input-linear")
    d.text(118.55,film_y,"Linear",size=5.55,color="green")
    d.arrow((state_x+2.85,final_y),(114.85,film_y),name="spatial-output")

    scale_x, shift_x, gelu_x = 125.65, 131.15, 138.2
    for cx, symbol in [(scale_x,"×"),(shift_x,"+")]:
        d.dot(cx,film_y,1.38,"green_fill","green",.55)
        d.text(cx,film_y,symbol,size=6.1,color="green")
    d.arrow((122.25,film_y),(scale_x-1.48,film_y))
    d.arrow((scale_x+1.48,film_y),(shift_x-1.48,film_y))
    d.arrow((shift_x+1.48,film_y),(gelu_x-3.75,film_y))
    d.rect(gelu_x-3.55,film_y-1.85,7.1,3.7,"green_line","green_fill",radius=.55)
    d.text(gelu_x,film_y,"GELU",size=5.55,color="green")

    time_x, time_y = 130.0, 47.4
    d.text(116.6,time_y,"t",size=6.3)
    d.arrow((118.05,time_y),(121.3,time_y))
    d.rect(121.5,time_y-2.10,17.0,4.2,"green_line","green_fill",radius=.6)
    d.text(time_x,time_y,"Fourier features",size=5.6,color="green")
    mlp_y, mlp_height = 35.75, 6.45
    d.arrow((time_x,time_y-2.28),(time_x,mlp_y+mlp_height+.18),color="green")
    d.stack(121.5,mlp_y,17.0,mlp_height,"green","time_mlp","Time MLP")
    for cx, label, text_x in [(scale_x,"1 + γ",122.35),(shift_x,"β",132.95)]:
        d.arrow((cx,mlp_y-1.8),(cx,film_y+1.5),color="green")
        d.text(text_x,32.82,label,size=5.6,color="green")

    d.arrow((gelu_x,film_y-2.0),(gelu_x,15.35))
    d.rect(gelu_x-5.5,10.75,11.0,4.5,"green_line","green_fill",radius=.6)
    d.text(gelu_x,13.0,"Linear head",size=5.45,color="green")
    d.arrow((gelu_x+5.72,13.0),(155.15,13.0))


def render(spec):
    if spec["schema"] != "pino_master_figure_v3":
        raise ValueError("Expected the paper-width PINO architecture specification")
    width,height=spec["figure_mm"]
    rc,_=publication_style(spec["typography"])
    rc.update({"svg.fonttype":"none","svg.hashsalt":"nonlocal-pino-architecture-wide"})
    with plt.rc_context(rc):
        fig=plt.figure(figsize=(width/25.4,height/25.4))
        ax=fig.add_axes([0,0,1,1],xlim=(0,width),ylim=(height,0))
        ax.set_axis_off()
        compose(Schematic(ax,spec["palette"],spec["stack_notation"]))
        for ext,relative in spec["repository_outputs"].items():
            path=ROOT / relative
            path.parent.mkdir(parents=True,exist_ok=True)
            metadata=({"Title":"Conditional nonlocal PINO","CreationDate":None,"ModDate":None} if ext=="pdf"
                      else {"Title":"Conditional nonlocal PINO","Date":None} if ext=="svg"
                      else {"Title":"Conditional nonlocal PINO"})
            fig.savefig(path,format=ext,dpi=spec["dpi"],metadata=metadata)
        plt.close(fig)
    svg=ROOT/spec["repository_outputs"]["svg"]
    ns="http://www.w3.org/2000/svg"
    ET.register_namespace("",ns)
    ET.register_namespace("xlink","http://www.w3.org/1999/xlink")
    doc=ET.parse(svg)
    root=doc.getroot()
    root.set("role","img")
    root.set("aria-labelledby","architecture-title architecture-desc")
    title=ET.Element(f"{{{ns}}}title",id="architecture-title")
    title.text="Conditional nonlocal PINO"
    desc=ET.Element(f"{{{ns}}}desc",id="architecture-desc")
    desc.text=("Two alternative encoders feed the spatial decoder, followed by time decoding and physics training. "
               "Normalized coordinates and sinusoidal Fourier features are linearly projected to initialize the spatial state. "
               "Regular geometry uses patch tokens and one spatial read. Parametric geometry uses separate "
               "boundary and bulk point encoders. One heterogeneous cross-attention module projects a shared query and reads each stream with separate keys and values. Its two "
               "messages are averaged before projection and residual update. "
               "A single stack shows one spatial layer with its alternative reads. The initial coordinate state h0 supplies its first query. "
               "The layer states descend the right-hand column. The final state enters the time decoder. The patch route ends at h1. "
               "The depth count sits at the lower right of every stacked block. "
               "Scalar time is encoded with case-specific time coordinates and Fourier features before the time MLP. "
               "Each FiLM layer transforms the hidden features, multiplies by one plus the time-dependent scale, adds the shift, "
               "and applies GELU. A linear head precedes the physical output map. Nonlocal spatial derivatives and a time "
               "JVP supply the PDE residual used in the physics loss. Field textures are schematic.")
    root.insert(0,title)
    root.insert(1,desc)
    doc.write(svg,encoding="utf-8",xml_declaration=True)
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines())+"\n")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec",type=Path,required=True)
    render(json.loads(parser.parse_args().spec.read_text()))
