import matplotlib.colors as colors
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.ticker import LogLocator

from snazzy_analysis import FrequencyAnalysis


def _set_optional_limits(ax, xmin=None, xmax=None, ymin=None, ymax=None):
    """Set only the axis bounds explicitly supplied by the caller."""
    if xmin is not None or xmax is not None:
        ax.set_xlim(left=xmin, right=xmax)
    if ymin is not None or ymax is not None:
        ax.set_ylim(bottom=ymin, top=ymax)


def set_darkbg(dark):
    plt.rcdefaults()
    plt.style.use("default" if not dark else "dark_background")


def plot_raw_signals(embryos, rc, title=None):
    with plt.rc_context(rc):
        fig_width = rc["figure.figsize"][0]
        fig, axes = plt.subplots(
            len(embryos),
            3,
            squeeze=False,
            figsize=(fig_width, 2.5 * (len(embryos))),
            gridspec_kw={"width_ratios": [2, 10, 10]},
        )
        fig.subplots_adjust(top=0.99, bottom=0.05, hspace=0.9, wspace=0.15)

        if title is not None:
            fig.suptitle(title, fontsize=rc["font.size"] * 2)
            fig.tight_layout(
                rect=[0, 0, 1, 0.95]
            )  # reserve 5% of vertical space at the top

        for axes, emb in zip(axes, embryos):
            label, left, right = axes

            time = emb.activity[:, 0] / 60
            active = emb.trace.active
            struct = emb.trace.struct
            left.plot(time, active, color="green")
            right.plot(time, struct, color="firebrick")

            # x axis
            left.set_xlabel("Time (mins)")
            time_min = time[0]
            time_max = time[len(time) - 1]
            minute_ticks = np.arange(time_min, time_max + 60, 60, int)
            left.set_xticks(minute_ticks, minute_ticks)
            right.set_xlabel("Time (mins)")
            right.set_xticks(minute_ticks, minute_ticks)

            # y axis
            left.set_ylabel("Intensity")
            right.set_ylabel("Intensity")

            # label
            label.axis("off")

            label.text(
                0.35,
                0.5,
                f"{emb.name}",
                va="center",
                ha="center",
                fontsize=rc["font.size"] * 1.5,
                rotation=90,
                transform=label.transAxes,
            )

    plt.show()


def plot_trace_with_overlay(
    time,
    dff,
    overlay,
    rc,
    color=None,
    xmin=None,
    xmax=None,
    xinterval=60,
    ymin=None,
    ymax=None,
    yinterval=1,
):
    with plt.rc_context(rc):
        if color is None:
            color = plt.rcParams["axes.prop_cycle"].by_key()["color"][9]

        fig = plt.figure()
        plt.plot(time, dff, color=color)
        plt.plot(time, overlay, color="orange")

        plt.xlabel("Time (mins)")
        ax = plt.gca()
        _set_optional_limits(ax, xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax)
        left, right = ax.get_xlim()
        x_limits = (left, right)
        if xinterval is not None:
            minute_ticks = np.arange(
                np.ceil(left / xinterval) * xinterval,
                right + np.finfo(float).eps,
                xinterval,
                dtype=int,
            )
            ax.set_xticks(minute_ticks, minute_ticks)
            ax.set_xlim(x_limits)

        plt.ylabel("ΔF/F")
        if ymin is not None and ymax is not None and abs(ymin - round(ymin)) < 0.2:
            rounded_ymin = round(ymin)
            dff_ticks = np.arange(rounded_ymin, ymax + yinterval, yinterval)
            ax.set_yticks(dff_ticks, dff_ticks)
        fig.tight_layout()
        plt.show()


def plot_trace(
    emb,
    time,
    dff,
    rc,
    color=None,
    xmin=None,
    xmax=None,
    xinterval=None,
    ymin=None,
    ymax=None,
    yinterval=1,
    ypad=15,
    bursts=False, 
    minibursts=False, 
    transition=False,
    save=False,
    path="None"
):
    with plt.rc_context(rc):
        if color is None:
            color = plt.rcParams["axes.prop_cycle"].by_key()["color"][9]

        fig = plt.figure()
        plt.plot(time, dff, color=color)

        # x axis
        plt.xlabel("Time (min)")
        ax = plt.gca()
        _set_optional_limits(ax, xmin=xmin, xmax=xmax)
        if xinterval is not None:
            left, right = ax.get_xlim()
            x_limits = (left, right)
            minute_ticks = np.arange(
                np.ceil(left / xinterval) * xinterval,
                right + np.finfo(float).eps,
                xinterval,
                dtype=int,
            )
            ax.set_xticks(minute_ticks, minute_ticks)
            ax.set_xlim(x_limits)

        # y axis
        plt.ylabel("ΔF/F", verticalalignment='baseline')
        _set_optional_limits(ax, ymin=ymin, ymax=ymax)
        if ymin is not None and ymax is not None:
            dff_ticks = [0.0, yinterval]
            ax.set_yticks(dff_ticks, dff_ticks)
        plt.gcf().axes[0].yaxis.set_label_position("right") 

        trace = emb.trace
        if bursts:
            peak_bounds = trace.peak_bounds_indices
            for s, e in peak_bounds:
                plt.fill_between(time[s:e], np.full_like(time[s:e], 0), dff[s:e], color="black", alpha=0.25)
            plt.scatter(time[trace.peak_idxes], dff[trace.peak_idxes], color="black", s=100)
        if minibursts:
            plt.scatter(time[trace.localpeak_idxes], dff[trace.localpeak_idxes], color="red", s=100)
        fig.tight_layout()

        if save:
            plt.savefig(path)
        plt.show()


def plot_spec(
    f,
    t,
    Zxx,
    mymap,
    rc,
    display_colorbar=True,
    xmin=None,
    xmax=None,
    ymin=None,
    ymax=None,
    vmax=None,
    vmin=None,
):
    with plt.rc_context(rc):
        fig = plt.figure()
        mag = abs(Zxx)
        max_mag = np.max(mag)
        if vmax is None:
            vmax = max_mag
        if vmin is None:
            vmin = 0.01 * vmax
        spec = plt.pcolormesh(
            t,
            f,
            mag,
            cmap=mymap,
            shading="nearest",
            snap=True,
            norm=colors.LogNorm(vmin=vmin, vmax=vmax),
        )

        # x axis
        plt.xlabel("Time (mins)", y=-0.25, labelpad=20)
        # set limits (seconds)
        ax = plt.gca()
        _set_optional_limits(
            ax,
            xmin=None if xmin is None else xmin * 60,
            xmax=None if xmax is None else xmax * 60,
            ymin=ymin,
            ymax=ymax,
        )  # time limits are supplied in minutes; plotted time is in seconds
        left_lim, right_lim = np.array(ax.get_xlim()) / 60
        x_limits = ax.get_xlim()
        # convert seconds to minutes for labels
        increment = 60
        minute_ticks = np.arange(left_lim, right_lim + increment, increment)
        second_ticks = [x * 60 for x in minute_ticks]
        plt.xticks(second_ticks, minute_ticks)
        ax.set_xlim(x_limits)

        # y axis
        plt.ylabel("Frequency (mHz)", labelpad=20)
        locs, _ = plt.yticks()
        plt.yticks(locs, [int(x * 1000) for x in locs])  # Hz to mHz

        # colorbar
        if display_colorbar:
            colorbar = plt.colorbar(spec, extend="max", aspect=10)
            colorbar.ax.set_yticks([0.1, 0.01, 0.001])
            colorbar.ax.set_title("Intensity\n($Log_{10}$)", y=-0.40)

    fig.tight_layout()
    plt.show()


def plot_scalogram(
    f,
    t,
    cwtmatr,
    mymap,
    rc,
    display_colorbar=True,
    xmin=None,
    xmax=None,
    ymin=None,
    ymax=None,
    xinterval=60,
    vmax=None,
    vmin=None,
    save=False,
    path="None"
):
    with plt.rc_context(rc):
        fig = plt.figure()
        mag = abs(cwtmatr)
        max_mag = np.max(mag)
        if vmax is None:
            vmax = max_mag
        if vmin is None:
            vmin = 0.01 * vmax
        
        scalogram = plt.pcolormesh(t, f, cwtmatr, cmap=mymap, norm=colors.LogNorm(vmin=vmin, vmax=vmax), rasterized=True)

        # x axis
        plt.xlabel("Time (mins)")
        ax_freq = plt.gca()
        _set_optional_limits(ax_freq, xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax)
        left, right = ax_freq.get_xlim()
        minute_ticks = np.arange(
            np.ceil(left / xinterval) * xinterval,
            right + np.finfo(float).eps,
            xinterval,
            dtype=int,
        )
        ax_freq.set_xticks(minute_ticks, minute_ticks)
        ax_freq.set_xlim(left, right)

        # y axis
        ax_period = ax_freq.twinx()
        ax_freq.set_yscale("log")
        ax_freq.set_ylabel("Frequency (mHz)", labelpad=25)
        freq_limits = ax_freq.get_ylim()
        freq_locator = LogLocator(base=10)
        y_ticks = freq_locator.tick_values(*sorted(freq_limits))
        y_ticks = [tick for tick in y_ticks if min(freq_limits) <= tick <= max(freq_limits)]
        # Keep decade ticks within the automatically selected or caller-supplied range.
        ax_freq.set_yticks(y_ticks, [f"{hz_to_mhz(t)} " for t in y_ticks])
        for label in ax_freq.get_yticklabels():
            label.set_verticalalignment('top')

        ax_period.set_ylabel("Period (min:s)", rotation=270, labelpad=35)
        ax_period.set_ylim(freq_limits)
        ax_period.set_yscale("log")
        ax_period.set_yticks(y_ticks, [f"  {fmt_period(t)}" for t in y_ticks])
        ax_period.set_ylim(freq_limits)
        for label in ax_period.get_yticklabels():
            label.set_verticalalignment('top')

        # colorbar
        if display_colorbar:
            colorbar = plt.colorbar(scalogram, extend="max", aspect=10)
            # colorbar.ax.set_yticks([0.1, 0.01, 0.001])
            colorbar.ax.set_title("Intensity\n($Log_{10}$)", y=-0.40)
        if save:
            plt.savefig(path, bbox_inches='tight')
        plt.show()

def fmt_period(f):
    p = 1 / f
    mins = int(p // 60)
    secs = int(p % 60)
    return f"{mins}:{secs:02d}"

def hz_to_mhz(f):
    return int(f*1000)



def plot_traces(
    embryos, rc, title=None, color=None, xmin=None, xmax=None, ymin=None, ymax=None, bursts=False, minibursts=False
):
    with plt.rc_context(rc):
        if color is None:
            color = plt.rcParams["axes.prop_cycle"].by_key()["color"][9]

        fig_width = rc["figure.figsize"][0]
        fig_height = rc["figure.figsize"][1]
        fig, axes = plt.subplots(
            len(embryos),
            2,
            squeeze=False,
            figsize=(fig_width, fig_height * (len(embryos))),
            gridspec_kw={"width_ratios": [1, 20]},
        )
        fig.subplots_adjust(top=0.99, bottom=0.05, hspace=0.9, wspace=0.15)

        if title is not None:
            fig.suptitle(title, fontsize=rc["font.size"] * 2)
            fig.tight_layout(
                rect=[0, 0, 1, 0.95]
            )  # reserve 5% of vertical space at the top

        for axes, emb in zip(axes, embryos):
            label, ax = axes
            trace = emb.trace
            time = trace.aligned_time
            dff = trace.aligned_dff
            ax.plot(time, dff, color=color)


            # x axis
            ax.set_xlabel("Time (mins)")
            _set_optional_limits(ax, xmin=xmin, xmax=xmax)
            left, right = ax.get_xlim()
            x_limits = (left, right)
            minute_ticks = np.arange(np.floor(left / 60) * 60, right + 60, 60, dtype=int)
            ax.set_xticks(minute_ticks + 30, minute_ticks)
            ax.set_xlim(x_limits)
            fig.tight_layout()

            # y axis
            ax.set_ylabel("ΔF/F")
            _set_optional_limits(ax, ymin=ymin, ymax=ymax)
            if ymin is not None and ymax is not None:
                increment = 0.5
                dff_ticks = np.arange(0, ymax + increment, increment)
                ax.set_yticks(dff_ticks, dff_ticks)

            # label
            label.axis("off")
            label.text(
                0,
                0.5,
                f"{emb.name}",
                va="center",
                ha="left",
                fontsize=rc["font.size"] * 1.5,
                rotation=90,
                transform=label.transAxes,
            )
            if bursts:
                for p in trace.peak_times:
                    p_time = trace.time_to_aligned_time(p)
                    ax.axvline(p_time, color="green", alpha=0.5)
                for b in trace.get_peak_bounds_times():
                    ax.axvspan((b[0]- trace.time[trace.aligned_offset])/60, (b[1] - trace.time[trace.aligned_offset])/60, color="green", alpha=0.3)
            if minibursts:
                for lp in trace.localpeak_times:
                    ax.axvline((lp - trace.time[trace.aligned_offset])/60, color="red", alpha=0.3)

    plt.show()


def plot_specs(
    embryos,
    mymap,
    rc,
    title=None,
    display_colorbar=True,
    xmin=None,
    xmax=None,
    ymin=None,
    ymax=None,
    vmax=None,
    vmin=None,
):
    with plt.rc_context(rc):
        fig_width = rc["figure.figsize"][0]
        fig_height = rc["figure.figsize"][1]
        fig, axes = plt.subplots(
            len(embryos),
            2,
            squeeze=False,
            figsize=(fig_width, fig_height * (len(embryos))),
            gridspec_kw={"width_ratios": [1, 20]},
        )
        fig.subplots_adjust(top=0.99, bottom=0.05, hspace=0.9, wspace=0.15)

        if title is not None:
            fig.suptitle(title, fontsize=rc["font.size"] * 2)
            fig.tight_layout(
                rect=[0, 0, 1, 0.95]
            )  # reserve 5% of vertical space at the top

        for axes, emb in zip(axes, embryos):
            label, ax = axes

            trace = emb.trace
            dff = trace.aligned_dff
            f, t, Zxx = FrequencyAnalysis.calculate_STFT(dff)

            mag = abs(Zxx)
            max_mag = np.max(mag)
            if vmax is None:
                vmax = max_mag
            if vmin is None:
                vmin = 0.01 * vmax
            spec = ax.pcolormesh(
                t,
                f,
                mag,
                cmap=mymap,
                shading="nearest",
                snap=True,
                norm=colors.LogNorm(vmin=vmin, vmax=vmax),
            )

            # x axis
            ax.set_xlabel("Time (mins)", y=-0.25, labelpad=20)
            # set limits (seconds)
            _set_optional_limits(
                ax,
                xmin=None if xmin is None else xmin * 60,
                xmax=None if xmax is None else xmax * 60,
            )  # time limits are supplied in minutes; plotted time is in seconds
            left_lim = ax.get_xlim()[0] / 60
            right_lim = ax.get_xlim()[1] / 60
            # convert seconds to minutes for labels
            increment = 60
            minute_ticks = np.arange(left_lim, right_lim + increment, increment)
            second_ticks = [x * 60 for x in minute_ticks]
            ax.set_xticks(second_ticks, minute_ticks)
            ax.set_xlim(left_lim * 60, right_lim * 60)

            # y axis
            ax.set_ylabel("Frequency (mHz)", labelpad=20)
            _set_optional_limits(ax, ymin=ymin, ymax=ymax)
            locs = ax.get_yticks()
            ax.set_yticks(locs, [int(x * 1000) for x in locs])  # Hz to mHz

            # colorbar
            if display_colorbar:
                colorbar = ax.colorbar(spec, extend="max", aspect=10)
                colorbar.ax.set_yticks([0.1, 0.01, 0.001])
                colorbar.ax.set_title("Intensity\n($Log_{10}$)", y=-0.40)

            # label
            label.axis("off")
            label.text(
                0,
                0.5,
                f"{emb.name}",
                va="center",
                ha="left",
                fontsize=rc["font.size"] * 1,
                rotation=90,
                transform=label.transAxes,
            )

    plt.show()


def plot_pointplot(
    dataframe,
    x,
    y,
    rc,
    category,
    linestyle=None,
    xlabels=None,
    errorbar="sd",
    ymin=None,
    ymax=None,
    yinterval=0.1,
    palette=None,
    save=False,
    title="None"
):
    with plt.rc_context(rc):
        fig, ax = plt.subplots()
        sns.set_theme(style="whitegrid", palette="colorblind", rc=rc)
        sns.pointplot(
            data=dataframe, x=x, y=y, hue=category, linestyle=linestyle, ax=ax, errorbar=errorbar, palette=palette, legend=True, err_kws={"color": "black", "linewidth": 2}
        )

        ax.set_xlabel(x)
        ax.set_ylabel(y)
        if xlabels is not None:
            ax.set_xticks(ticks=list(range(len(xlabels))), labels=xlabels)
        plt.xticks(rotation=45)
        _set_optional_limits(ax, ymin=ymin, ymax=ymax)
        if ymin is not None and ymax is not None:
            dff_ticks = np.arange(ymin, ymax + yinterval, yinterval)
            dff_ticks = [tick for tick in dff_ticks]
            ax.set_yticks(dff_ticks, dff_ticks)

        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        fig.tight_layout(pad=0)
        if save:
            plt.savefig(f"{title}")
        plt.show()


def plot_cdf(dataframe, 
             x, 
             category, 
             rc,
             path=None,
             save=False):
    with plt.rc_context(rc):
        fig_height = rc["figure.figsize"][1]
        fig, ax = plt.subplots(figsize=(fig_height, fig_height))
        sns.set_theme(style="whitegrid", palette="colorblind", rc=rc)
        sns.ecdfplot(data=dataframe, x=x, hue=category, ax=ax)
        legend = ax.get_legend()
        if legend is not None:
            sns.move_legend(
                ax,
                "lower center",
                bbox_to_anchor=(0.5, 1.1),
                ncol=3,
                title=None,
                frameon=False,
            )
        ax.set_xlabel(x)
        ax.set_ylabel("Proportion")

        if save:
            plt.savefig(path)
        plt.show()
