import numpy
import pandas
import conntility

from scipy.stats import hypergeom
from connalysis.randomization import ER_shuffle, run_DD2_model
from connalysis.modelling import conn_prob_2nd_order_model
from connalysis.randomization.randomization import random_geometric_model, stochastic_spread_model


def build_immature_model(n_neurons, volume_dimensions, radius_column,
                         sgsg_n_neighbors, sgsg_n_pick, sgsg_q, sgsg_protected,
                         frac_shaft):
    
    pts = numpy.random.rand(n_neurons, len(volume_dimensions)) * volume_dimensions.reshape((1, -1))
    pts_df = pandas.DataFrame(pts, columns=["x", "y", "z"])
    rgm = random_geometric_model(pts, n_neighbors=sgsg_n_neighbors,
                                 n_pick=sgsg_n_pick, mirror=False).astype(bool)  # !!!!
    valid = numpy.array(rgm.sum(axis=0) > 0)[0]
    rgm = rgm[numpy.ix_(valid, valid)]
    pts_df = pts_df.loc[valid].reset_index(drop=True)
    mat = stochastic_spread_model(rgm, n_protected=sgsg_protected, q=sgsg_q)
    M = conntility.ConnectivityMatrix(mat, vertex_properties=pts_df)
    M.add_edge_property("shaft", numpy.random.rand(mat.nnz) < frac_shaft)
    M.add_vertex_property("node_id", numpy.arange(len(M)))
    radial_dist = numpy.linalg.norm(M.vertices[["x", "z"]] - M.vertices[["x", "z"]].mean(), axis=1)
    M.add_vertex_property("in_column", radial_dist < radius_column)
    dend_len = 10 * M._edge_indices["col"].value_counts().reindex(numpy.arange(len(M)))
    M.add_vertex_property("dendrite_length", dend_len)

    return M

def build_ER_control(reference):
    mat = ER_shuffle(reference.matrix)
    frac_shaft= reference.edges["shaft"].mean()
    M = conntility.ConnectivityMatrix(mat, vertex_properties=reference._vertex_properties.drop(columns=["dendrite_length"]))
    dend_len = 10 * M._edge_indices["col"].value_counts().reindex(numpy.arange(len(M)))
    M.add_vertex_property("dendrite_length", dend_len)
    M.add_edge_property("shaft", numpy.random.rand(len(M.edges)) < frac_shaft)
    return M

def build_DD2_control(reference, global_con_prob_scalar=1.0):
    model_params_dd2 = conn_prob_2nd_order_model(reference.matrix.tocsc(), reference.vertices, bin_size_um=20.0)
    print(model_params_dd2)
    model_params_dd2["exp_model_scale"] *= global_con_prob_scalar
    print(model_params_dd2)
    mat = run_DD2_model(reference.matrix, reference.vertices, model_params_dd2=model_params_dd2)
    # mat = mat.tocoo()
    # if mat.nnz > reference.matrix.nnz:
    #     from scipy.sparse import coo_matrix
    #     idxx_ = numpy.random.choice(mat.nnz, reference.matrix.nnz, replace=False)
    #     mat = coo_matrix((mat.data[idxx_],
    #                       (mat.row[idxx_], mat_col[idxx_])))
    frac_shaft= reference.edges["shaft"].mean()
    M = conntility.ConnectivityMatrix(mat, vertex_properties=reference._vertex_properties.drop(columns=["dendrite_length"]))
    dend_len = 18 * M._edge_indices["col"].value_counts().reindex(numpy.arange(len(M)))
    M.add_vertex_property("dendrite_length", dend_len)
    M.add_edge_property("shaft", numpy.random.rand(len(M.edges)) < frac_shaft)
    return M

def pruning_from_edge_participation_exp(ep, scale_pruned, frac_pruned):
    p_prune = numpy.exp(-ep.sum(axis=1) / scale_pruned)
    p_prune = p_prune + 1E-60

    def _filter(df):
        idx = df[["node_id:row", "node_id:col"]].rename(
            columns={"node_id:row": "row", "node_id:col": "col"}
        )[["row", "col"]]
        idx = pandas.MultiIndex.from_frame(idx)
        p = p_prune[idx]
        n = int(len(df) * frac_pruned)

        to_prune = numpy.random.choice(len(df), n, replace=False,
                                       p=p/p.sum())
        return ~numpy.isin(range(len(df)), to_prune)
    return _filter

def pruning_from_edge_participation(ep, frac_pruned):
    p_prune = 1.0 / (ep.sum(axis=1) * 1E-6)

    def _filter(df):
        idx = df[["node_id:row", "node_id:col"]].rename(
            columns={"node_id:row": "row", "node_id:col": "col"}
        )[["row", "col"]]
        idx = pandas.MultiIndex.from_frame(idx)
        p = p_prune[idx]
        n = int(len(df) * frac_pruned)

        to_prune = numpy.random.choice(len(df), n, replace=False,
                                       p=p/p.sum())
        return ~numpy.isin(range(len(df)), to_prune)
    return _filter

def pruning_randomly(frac_pruned):
    def _filter(df):
        n = int(len(df) * frac_pruned)
        to_prune = numpy.random.choice(len(df), n, replace=False)
        return ~numpy.isin(range(len(df)), to_prune)
    return _filter

def expected_jaccard_distribution_for(N, n, bins):
    x = numpy.arange(n + 1)
    x_union = 2 * n - x
    x_jaccard = x / x_union
    x_p = hypergeom(N, n, n).pmf(x)
    expected_p = numpy.array([x_p[(x_jaccard >= _fr) & (x_jaccard < _to)].sum()
                             for _fr, _to in zip(bins[:-1], bins[1:])])
    expected_p = expected_p / expected_p.sum()
    return expected_p
