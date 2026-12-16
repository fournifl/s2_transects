from s2_transects.core import extraction

def main(conf):

    extraction.run(
        conf.data_dir,
        conf.transects_path,
        conf.step,
        conf.site,
        conf.outdir
    )
