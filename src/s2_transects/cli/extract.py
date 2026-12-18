from s2_transects.core import extraction

def main(conf):

    extraction.run(conf.source,
                   conf.data_dir,
                   conf.transects_path,
                   conf.id_col,
                   conf.step,
                   conf.outdir,
                   conf.eodag_search,
                   conf.site)