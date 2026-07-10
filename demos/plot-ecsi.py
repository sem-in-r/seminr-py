"""Plotting the ECSI model family: DOT path diagrams and statistical plots.

Mirrors seminr's plotting vignette surface: ``plot(model)`` diagrams for a
specified, estimated, and bootstrapped PLS model (plus a theme variant and the
HTMT network), a CBSEM diagram, and the matplotlib statistical plots. Diagram
files are written to a temporary directory; the DOT source itself needs no
renderer.

Run: python demos/plot-ecsi.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from seminr import (
    bootstrap_model,
    composite,
    constructs,
    estimate_cbsem,
    estimate_pls,
    interaction_term,
    multi_items,
    orthogonal,
    paths,
    plot,
    plot_htmt,
    predict_pls,
    reflective,
    relationships,
    reliability_table,
    save_plot,
    seminr_theme_dark,
    single_item,
    summarize,
)
from seminr.datasets import load_mobi
from seminr.plotting import (
    plot_predict_error,
    plot_reliability_table,
    slope_analysis,
)
from seminr.plotting._render import renderer_available


def main() -> None:
    mobi = load_mobi()
    out = Path(tempfile.mkdtemp(prefix="seminr-plots-"))
    has_renderer = renderer_available()
    image_ext = "png" if has_renderer else "dot"
    if not has_renderer:
        print("No Graphviz renderer found: writing .dot sources instead of images.")

    mobi_mm = constructs(
        composite("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
        composite("Expectation", multi_items("CUEX", [1, 2, 3])),
        composite("Quality", multi_items("PERQ", [1, 2, 3, 4, 5, 6, 7])),
        composite("Value", multi_items("PERV", [1, 2])),
        composite("Satisfaction", multi_items("CUSA", [1, 2, 3])),
        composite("Complaints", single_item("CUSCO")),
        composite("Loyalty", multi_items("CUSL", [1, 2, 3])),
    )
    mobi_sm = relationships(
        paths(from_="Image", to=["Expectation", "Satisfaction", "Loyalty"]),
        paths(from_="Expectation", to=["Quality", "Value", "Satisfaction"]),
        paths(from_="Quality", to=["Value", "Satisfaction"]),
        paths(from_="Value", to=["Satisfaction"]),
        paths(from_="Satisfaction", to=["Complaints", "Loyalty"]),
        paths(from_="Complaints", to=["Loyalty"]),
    )

    # -- specified (unestimated) preview ------------------------------------
    print("\n== Plotting the ECSI model ==")
    spec = plot(mobi_mm, title="ECSI measurement spec")
    spec.save(str(out / f"spec_measurement.{image_ext}"))
    print(f"Measurement-model preview saved to {out / f'spec_measurement.{image_ext}'}")

    # -- estimated PLS model -------------------------------------------------
    model = estimate_pls(mobi, mobi_mm, mobi_sm)
    diagram = plot(model, title="ECSI (PLS)")
    print("\nDOT source (first lines):")
    print("\n".join(diagram.dot.splitlines()[:6]))
    diagram.save(str(out / f"pls_ecsi.{image_ext}"))
    save_plot(str(out / "pls_ecsi.dot"))  # save_plot() reuses the last plot
    print(f"Saved estimated-model diagram to {out / f'pls_ecsi.{image_ext}'}")

    plot(model, title="ECSI (dark theme)", theme=seminr_theme_dark()).save(
        str(out / f"pls_ecsi_dark.{image_ext}")
    )
    print(f"Saved dark-theme variant to {out / f'pls_ecsi_dark.{image_ext}'}")

    # -- bootstrapped model: stars + confidence intervals on the edges -------
    boot = bootstrap_model(model, nboot=100, seed=123, cores=1)
    plot(boot, title="ECSI (bootstrapped)", alpha=0.05).save(
        str(out / f"pls_ecsi_boot.{image_ext}")
    )
    print(f"Saved bootstrapped plot to {out / f'pls_ecsi_boot.{image_ext}'}")

    # -- HTMT discriminant-validity network ----------------------------------
    plot_htmt(boot, omit_threshold_edges=False).save(str(out / f"htmt.{image_ext}"))
    print(f"Saved HTMT plot to {out / f'htmt.{image_ext}'}")

    # -- CBSEM diagram (net-new DOT design; R delegates these to semPlot) ----
    cbsem = estimate_cbsem(
        mobi,
        constructs(
            reflective("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
            reflective("Expectation", multi_items("CUEX", [1, 2, 3])),
            reflective("Satisfaction", multi_items("CUSA", [1, 2, 3])),
        ),
        relationships(paths(from_=["Image", "Expectation"], to="Satisfaction")),
        estimator="ML",
    )
    plot(cbsem, title="CBSEM (standardized)").save(str(out / f"cbsem.{image_ext}"))
    print(f"Saved CBSEM diagram to {out / f'cbsem.{image_ext}'}")

    # -- statistical plots (matplotlib) --------------------------------------
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        print("\nmatplotlib not installed: skipping the statistical plots.")
        return

    print("\n== Statistical plots (matplotlib) ==")
    plot_reliability_table(reliability_table(model)).savefig(out / "reliability.png")
    print(f"Saved reliability chart to {out / 'reliability.png'}")

    moderated = estimate_pls(
        mobi,
        constructs(
            composite("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
            composite("Expectation", multi_items("CUEX", [1, 2, 3])),
            composite("Value", multi_items("PERV", [1, 2])),
            composite("Satisfaction", multi_items("CUSA", [1, 2, 3])),
            interaction_term(iv="Image", moderator="Expectation", method=orthogonal),
        ),
        relationships(
            paths(
                from_=["Image", "Expectation", "Value", "Image*Expectation"],
                to="Satisfaction",
            )
        ),
    )
    slope_analysis(moderated, "Satisfaction", "Expectation", "Image").savefig(
        out / "slope_analysis.png"
    )
    print(f"Saved slope analysis to {out / 'slope_analysis.png'}")

    prediction = predict_pls(model, no_folds=5, seed=42)
    plot_predict_error(summarize(prediction), "CUSA1").savefig(out / "predict_error.png")
    print(f"Saved predictive-error density to {out / 'predict_error.png'}")


if __name__ == "__main__":
    main()
