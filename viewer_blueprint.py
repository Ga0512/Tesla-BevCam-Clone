"""Layout da dashcam e da reconstrução no Rerun."""

from pathlib import Path

import rerun.blueprint as rrb


def save_blueprint(path: Path, immersive: bool = False) -> None:
    # A câmera virtual acompanha o ego por trás, acima e no eixo da via.
    eye = (0.0, -5.5, 3.1) if immersive else (0.0, -11.0, 6.5)
    target = (0.0, 19.0, 0.0) if immersive else (0.0, 17.0, 0.3)
    blueprint = rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(
                name="Reality View",
                origin="/world",
                background=[42, 50, 60],
                line_grid=rrb.LineGrid3D(visible=False),
                eye_controls=rrb.EyeControls3D(
                    position=eye,
                    look_target=target,
                    eye_up=(0.0, 0.0, 1.0),
                ),
            ),
            rrb.Spatial2DView(name="Dashcam", origin="/camera/front"),
            column_shares=[2.2, 1.0],
        ),
        collapse_panels=True,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    blueprint.save("BevTesla DA2", path)


if __name__ == "__main__":
    save_blueprint(Path("pointclouds/viewer.rbl"))
