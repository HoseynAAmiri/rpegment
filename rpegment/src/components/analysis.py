from dash import Dash, dcc, html

from . import ids, image


def render(app: Dash) -> html.Div:
    return html.Div(
        className="analysis-grid",
        children=[
            html.Div(
                className="graph-frame",
                children=[
                    dcc.Loading(
                        id=ids.LOADING_ANALYSIS,
                        type="circle",
                        children=[
                            image.render(
                                ids.IMAGE_ANALYSIS,
                                height="420px",
                                empty_message="Load a sample or segment an image to inspect morphology",
                            )
                        ],
                    )
                ],
            ),
            html.Div(
                className="graph-frame",
                children=[
                    image.render(
                        ids.ANALYSIS_HISTOGRAM,
                        modebar="hover",
                        height="420px",
                        empty_message="Metric distribution will appear here",
                    )
                ],
            ),
        ],
    )
