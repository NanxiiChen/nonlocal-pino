"""Measured per-stage native convergence of the rolling cold PINO."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
import numpy as np

from docs.tasks.spinodal_direct_analysis import BAND, DEVELOPMENT, HELD_OUT, clearances, regions
from docs.tasks.spinodal_direct_solve import read_fields, read_json
from docs.tasks.spinodal_spatial_jvp_figures import COLORS, audit_pdf, plt, save, style


def plot(root, output, font, pdffonts):
    output.mkdir(exist_ok=False)
    font=font.resolve(strict=True)
    provenance={}
    stages=["coarse","fine"]
    if (root/"fine-extension/summary.json").is_file():
        stages.append("fine-extension")
    with mpl.rc_context(style(font)):
        figure,axes=plt.subplots(1,len(stages),figsize=(170/25.4,63/25.4))
        for ax,stage in zip(axes,stages,strict=True):
            folder=root/stage
            rows=[json.loads(line) for line in (folder/"history.jsonl").read_text().splitlines()]
            meta=json.loads((folder/"config.json").read_text())
            hours=np.array([row["seconds"] for row in rows])/3600
            series=np.array([[row["native"][str(i)] for i in DEVELOPMENT]+[row["native_mean"]] for row in rows])
            if np.any(np.diff(hours)<=0) or np.any(series<=0):
                raise ValueError("Native convergence requires positive ordered measured values")
            for color,values in zip(COLORS,series.T):
                ax.plot(hours,values,color=color,lw=.8,marker="o",ms=1.5)
            ax.set(xlabel="Stage training time (h)",yscale="log")
            ax.set_title("Fine extension" if stage=="fine-extension" else f"{stage.capitalize()} graph")
            ax.yaxis.set_major_locator(LogLocator(base=10,subs=(1,2,5)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value,_:f"{value:g}"))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.spines[["top","right"]].set_visible(False)
            provenance[stage]=dict(graph=meta["graph"],width=384,steps=[r["step"] for r in rows],
                                   measured_stage_hours=hours.tolist(),source=str(folder/"history.jsonl"))
        axes[0].set_ylabel("Native rel. L² error")
        legend=[Line2D([0],[0],color=color,label=label,lw=.85)
                for color,label in zip(COLORS,(*map(str,DEVELOPMENT),"Monitor mean"))]
        figure.legend(handles=legend,loc="upper center",ncol=3)
        figure.subplots_adjust(left=.095,right=.98,bottom=.20,top=.74,wspace=.30)
        path=output/"rolling-native-convergence"
        save(figure,path)
    inspection=audit_pdf(path.with_suffix(".pdf"),pdffonts,text_probe="Stage training time")
    provenance.update(font=str(font),pdf=inspection,values="Raw recorded native development error ratios",
                      time_scope="Each panel uses its own trainer's recorded in-process elapsed time")
    selection=root/"native-validation-checkpoints.json"
    if selection.is_file():
        provenance["selection"]=selection_curve(selection,output,font,pdffonts)
    if (root/"fem-complete").is_file():
        provenance["fem"]=fem_figures(root,output,font,pdffonts)
    (output/"figures.json").write_text(json.dumps(provenance,indent=2)+"\n")


def selection_curve(source,output,font,pdffonts):
    result=json.loads(source.read_text())
    rows=result["results"]
    steps=[row["step"] for row in rows]
    full=[row["native_mean"] for row in rows]
    two=[np.mean([row["native"][str(i)] for i in DEVELOPMENT]) for row in rows]
    selected=result["selected"]
    path=output/"native-validation-selection"
    with mpl.rc_context(style(font)):
        figure,ax=plt.subplots(figsize=(85/25.4,62/25.4))
        ax.plot(steps,full,color=COLORS[2],marker="o",ms=2,lw=.85,label="34-case mean")
        ax.plot(steps,two,color=COLORS[3],marker="o",ms=2,lw=.85,label="2-case mean")
        ax.plot(selected["step"],selected["native_mean"],marker="o",ms=3,color="#333333",ls="",label="Selected")
        ax.set(xlabel="Training updates",ylabel="Native rel. L² error",yscale="log")
        ax.yaxis.set_major_locator(LogLocator(base=10,subs=(1,2,5)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value,_:f"{value:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.spines[["top","right"]].set_visible(False)
        ax.legend(loc="best")
        figure.subplots_adjust(left=.20,right=.97,bottom=.19,top=.96)
        save(figure,path)
    return dict(source=str(source),selected_step=selected["step"],
                pdf=audit_pdf(path.with_suffix(".pdf"),pdffonts,width_mm=85,text_probe="Training updates"))


def fem_figures(root,output,font,pdffonts):
    labels=("coarse-as-trained","native-selected","final-endpoint")
    names=("Coarse endpoint","34-case selected","Fine endpoint")
    reports=[read_json(root/label/"report.json") for label in labels]
    curve_colors=COLORS[:3]
    if reports[1]["checkpoint_sha256"]==reports[2]["checkpoint_sha256"]:
        labels=labels[:2];reports=reports[:2]
        names=("Coarse endpoint","Selected fine endpoint")
        curve_colors=(COLORS[0],COLORS[2])
    times=read_fields(root/labels[0]/"prediction-1025.npz",("time",))["time"]
    with mpl.rc_context(style(font)):
        figure,axes=plt.subplots(2,3,figsize=(170/25.4,81/25.4),sharex=True,sharey=True)
        for pos,(ax,index) in enumerate(zip(axes.flat,HELD_OUT,strict=True)):
            for color,report in zip(curve_colors,reports,strict=True):
                row=next(r for r in report["rows"] if r["index"]==index)
                ax.plot(times,row["fem"]["by_time"],color=color,lw=.85,marker="o",ms=2)
            ax.axhline(.05,color="#555555",lw=.5,ls=":")
            ax.set_title(str(index))
            ax.set_xticks(times)
            if pos%3==0:
                ax.set_ylabel("Phase rel. L² error")
            if pos>=3:
                ax.set_xlabel("Physical time")
        legend=[Line2D([0],[0],color=color,label=name,lw=.85)
                for color,name in zip(curve_colors,names,strict=True)]
        figure.legend(handles=legend,loc="upper center",ncol=3)
        figure.subplots_adjust(left=.108,right=.98,top=.81,bottom=.15,wspace=.15,hspace=.39)
        save(figure,output/"fem-heldout-time")
    prior_path=Path("reports/spinodal-direct-horizon-20261122/results.json")
    prior=read_json(prior_path)
    geometry=prior["specification"]["geometry"]
    map_indices=(1026,1028)
    plotted=[]
    for index in map_indices:
        source=Path(prior["cases"][str(index)]["sources"]["baseline"])
        mesh=read_fields(source,("mesh_points","mesh_cells","points","holes"))
        fields=read_fields(root/"native-selected"/f"prediction-{index}.npz",("phi","fem","points","time"))
        np.testing.assert_array_equal(fields["points"],mesh["points"])
        np.testing.assert_array_equal(fields["time"],times)
        masks=regions(*clearances(mesh["points"],mesh["holes"],geometry))
        plotted.append((mesh,masks,fields["phi"][-1]-fields["fem"][-1]))
    amplitude=max(np.max(np.abs(diff)) for _,_,diff in plotted)
    limit=float(np.ceil(amplitude*10)/10)
    cmap=LinearSegmentedColormap.from_list("signed_phase_error",["#3C5488","#F7F7F7","#E64B35"])
    norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit)
    with mpl.rc_context(style(font)):
        figure,axes=plt.subplots(2,2,figsize=(85/25.4,80/25.4))
        cx,cy=geometry["center"];a,b=geometry["axes"]
        for row,(index,(mesh,masks,diff)) in enumerate(zip(map_indices,plotted,strict=True)):
            polygons=mesh["mesh_points"][mesh["mesh_cells"]]
            for col,(region,title) in enumerate((("inner","Interior"),("wall","Wall band"))):
                ax=axes[row,col];mask=masks[region]
                collection=PolyCollection(polygons[mask],cmap=cmap,norm=norm,edgecolors="face",linewidths=.06)
                collection.set_array(diff[mask]);ax.add_collection(collection)
                ax.add_patch(Ellipse((cx,cy),2*a,2*b,fill=False,linewidth=.5,edgecolor="#333333"))
                for x,y,radius in mesh["holes"]:
                    ax.add_patch(Circle((x,y),radius,fill=False,linewidth=.5,edgecolor="#333333"))
                ax.set(xlim=(cx-a-.015,cx+a+.015),ylim=(cy-b-.015,cy+b+.015),aspect="equal")
                ax.set_axis_off()
                if row==0:
                    ax.set_title(title)
                if col==0:
                    ax.text(-.04,.5,str(index),rotation=90,va="center",ha="center",transform=ax.transAxes)
        colorbar=figure.colorbar(mpl.cm.ScalarMappable(norm=norm,cmap=cmap),
                                 cax=figure.add_axes([.22,.12,.60,.023]),orientation="horizontal")
        colorbar.solids.set_rasterized(False)
        colorbar.set_label("Signed phase error",labelpad=1)
        figure.suptitle(f"Physical time {times[-1]:g}",fontsize=7)
        figure.subplots_adjust(left=.08,right=.98,top=.81,bottom=.23,wspace=.08,hspace=.13)
        save(figure,output/"fem-regional-differences")
    return dict(reports=[str(root/label/"report.json") for label in labels],time=times.tolist(),
                map_indices=map_indices,wall_band=BAND,map_mesh_source=str(prior_path),
                difference="Selected PINO minus FEM at original cell-centroid queries; no display interpolation",
                color_limit=limit,
                pdf={"time":audit_pdf(output/"fem-heldout-time.pdf",pdffonts),
                     "maps":audit_pdf(output/"fem-regional-differences.pdf",pdffonts,width_mm=85)})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("study","output","font","pdffonts"):
        parser.add_argument("--"+key,type=Path,required=True)
    options=parser.parse_args()
    plot(options.study,options.output,options.font,options.pdffonts)
