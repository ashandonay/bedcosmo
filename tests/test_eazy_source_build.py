"""An EAZY source build produces the inputs consumed by the shared prior builder."""

import json

import pandas as pd
import pytest

from bedcosmo.num_visits.empirical.eazy import build_source
from bedcosmo.num_visits.empirical.paths import get_template_dir


@pytest.mark.parametrize("custom_output", [False, True])
def test_eazy_source_writes_combined_coefficients_and_provenance(
    tmp_path, monkeypatch, custom_output
):
    monkeypatch.setenv("SCRATCH", str(tmp_path))
    build_name = "empirical_prior/eazy-test"
    output_dir = tmp_path / "custom-eazy-source" if custom_output else None
    bank = output_dir / "templates" if output_dir else get_template_dir(build_name)
    bank.mkdir(parents=True)
    (bank / "custom.param").write_text("1 component_01.dat 1.0\n")
    (bank / "component_01.dat").write_text("4000 1\n5000 1\n")
    desi_dir = tmp_path / "desi"
    desi_dir.mkdir()

    def combine(_healpix, *, out, **_kwargs):
        out.write_text("a1,log_c_scale,z,quality_pass\n1,4,0.5,True\n")

    monkeypatch.setattr(build_source, "combine_healpix_weights", combine)
    monkeypatch.setattr(
        build_source,
        "discover_desi_manifest",
        lambda *_args, **_kwargs: pd.DataFrame({"targetid": [1], "healpix": [23040], "z": [0.5]}),
    )
    result = build_source.build_source(
        build_name=build_name,
        output_dir=output_dir,
        template_param="custom.param",
        desi_dir=desi_dir,
        healpix=(23040,),
        skip_desi=True,
        skip_fit=True,
    )
    assert result["weights_csv"].read_text().startswith("a1,log_c_scale,z")
    provenance = json.loads(result["build_provenance"].read_text())
    assert provenance["kind"] == "empirical_sed_prior_build"
    assert provenance["template"]["template_param"] == "custom.param"
    if custom_output:
        assert result["prior_dir"] == output_dir
        assert result["candidate_manifest"].parent == output_dir


def test_eazy_custom_output_routes_patch_fits_and_manifest(tmp_path, monkeypatch):
    output_dir = tmp_path / "custom-prior"
    bank = output_dir / "templates"
    bank.mkdir(parents=True)
    (bank / "custom.param").write_text("1 component_01.dat 1.0\n")
    (bank / "component_01.dat").write_text("4000 1\n5000 1\n")
    monkeypatch.setattr(
        build_source,
        "discover_desi_manifest",
        lambda *_args, **_kwargs: pd.DataFrame({"targetid": [1], "healpix": [23040], "z": [0.5]}),
    )
    commands = []
    monkeypatch.setattr(build_source, "_run", lambda command, **_kwargs: commands.append(command))
    build_source.build_source(
        build_name="empirical_prior/eazy12",
        output_dir=output_dir,
        template_param="custom.param",
        desi_dir=tmp_path / "desi",
        healpix=(23040,),
        skip_desi=True,
        skip_combine=True,
    )
    command = commands[0]
    assert command[command.index("--outdir") + 1] == str(output_dir / "healpix/hp23040")
    assert command[command.index("--target-manifest") + 1] == str(
        output_dir / "desi_candidate_manifest.csv"
    )
