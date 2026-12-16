import sys
from pathlib import Path
import traceback
from typing import Annotated
from datetime import datetime
import yaml
from pydantic import BaseModel

import typer

from s2_transects.cli import extract


app = typer.Typer(no_args_is_help=True)


# class RefImg(BaseModel):
#     fname: Path
#     f_rois_fm: Path
#     f_gcps: Path


class AppConfig(BaseModel):
    site: str
    data_dir: Path
    transects_path: Path
    step: int
    outdir: Path


def load_config(path: str) -> AppConfig:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return AppConfig(**data)  # validation automatique

@app.command()
def main(
    input_yaml: Annotated[
        Path,
        typer.Argument(
            exists=True,
            dir_okay=True,
            help="Input yaml file containing parameters",
        ),
    ],
):
    # load configuration file
    conf = load_config(input_yaml)

    if not conf.data_dir.exists():
        raise typer.Exit("Input data dir does not exist")

    # create outdir
    conf.outdir.mkdir(exist_ok=True, parents=True)

    try:
        # compute data extraction
        print(f'compute data extraction along transects at {conf.site}')
        extract.main(conf)


    except Exception as e:  # noqa: BLE001
        typer.secho(f"An error occurred: {e}", fg=typer.colors.RED)
        typer.echo(traceback.format_exc())
        sys.exit(1)

if __name__ == "__main__":
    app()
