import pandas
import numpy

from scipy.stats import hypergeom

def add_degrees(M):
    bins_ = numpy.arange(len(M) + 1)
    indegs = numpy.histogram(M.matrix.astype(int).astype(bool).col,
                              bins=bins_)[0]
    outdegs = numpy.histogram(M.matrix.astype(int).astype(bool).row,
                              bins=bins_)[0]
    # indegs = M._edge_indices["col"].value_counts().reindex(range(len(M)), fill_value=0)
    # outdegs = M._edge_indices["row"].value_counts().reindex(range(len(M)), fill_value=0)

    M.add_vertex_property("indegrees", indegs)
    M.add_vertex_property("outdegrees", outdegs)

def add_spine_ratio(M):
    if "spine_ratio" in M.vertex_properties:
        M._vertex_properties = M._vertex_properties.drop(columns="spine_ratio")
    idx_ = numpy.arange(len(M))
    spine_indegs = M.filter("shaft").eq(False)._edge_indices["col"].value_counts().reindex(idx_)
    ttl_indegs = M._edge_indices["col"].value_counts().reindex(idx_)
    spine_ratio = spine_indegs.div(ttl_indegs, fill_value=0)
    M.add_vertex_property("spine_ratio", spine_ratio.to_numpy())

def overlap_incoming_population_analysis(M):
    indegs = M.vertices["indegrees"].to_numpy()
    spine_ratio = M.vertices["spine_ratio"].to_numpy()
    mat = M.matrix.tocsr().astype(bool).astype(int)
    idx_ = numpy.triu_indices_from(mat, 1)

    intersec_sz = mat.transpose() * mat
    intersec_sz = numpy.array(intersec_sz.todense())
    union_sz = (indegs.reshape((-1, 1)) + indegs.reshape((1, -1))) - intersec_sz

    jaccard_index = intersec_sz / union_sz
    d_row, d_col = numpy.meshgrid(indegs, indegs)
    mn_spine_ratio = (spine_ratio.reshape((-1, 1)) + spine_ratio.reshape((1, -1))) / 2
    sp_row, sp_col = numpy.meshgrid(spine_ratio, spine_ratio)

    expected_intersec = hypergeom(len(M), d_row, d_col)
    nrml_inters = (intersec_sz - expected_intersec.mean()) / (expected_intersec.std() + 1E-20)

    return pandas.DataFrame({
        "intersection_size": intersec_sz[idx_],
        "union_size": union_sz[idx_],
        "jaccard": jaccard_index[idx_],
        "degree_a": d_row[idx_],
        "degree_b": d_col[idx_],
        "mean_spine_ratio": mn_spine_ratio[idx_],
        "spine_ratio_a": sp_row[idx_],
        "spine_ratio_b": sp_col[idx_],
        "intersection_zscore": nrml_inters[idx_]
    })

def expected_jaccard_distribution_for(N, n, bins):
    x = numpy.arange(n + 1)
    x_union = 2 * n - x
    x_jaccard = x / x_union
    x_p = hypergeom(N, n, n).pmf(x)
    expected_p = numpy.array([x_p[(x_jaccard >= _fr) & (x_jaccard < _to)].sum()
                             for _fr, _to in zip(bins[:-1], bins[1:])])
    expected_p = expected_p / expected_p.sum()
    return expected_p
