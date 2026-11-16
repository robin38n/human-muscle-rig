import numpy as np

from pipeline import verify


def test_highlight_fraction_counts_red_also_under_the_xray_veil():
    image = np.full((10, 10, 3), (150, 152, 158), np.uint8)  # muscle grey
    image[:3] = (214, 48, 38)  # the highlight colour
    image[3:5] = (167, 58, 52)  # the same under a 22 % grey veil
    image[5:6] = (232, 226, 205)  # bone
    assert verify.highlight_fraction(image) == 0.5


def test_contacts_notice_a_structure_that_sinks_into_its_neighbour():
    import numpy as np

    from pipeline import model, pose
    from tests.shapes import box, chain_skeleton

    sk = chain_skeleton()
    parts = [(box((-0.05, 0.0, -0.05), (0.05, 0.6, 0.05)), 0), (box((0.052, 0.0, -0.05), (0.15, 0.6, 0.05)), 1)]
    V = np.concatenate([v for (v, _), _ in parts])
    F = np.concatenate([f + 8 * k for k, ((_, f), _) in enumerate(parts)])
    joints = np.zeros((16, 4), np.uint16)
    joints[8:, 0] = 1  # the second column hangs on the joint at y = 0.3
    weights = np.zeros((16, 4), np.float32)
    weights[:, 0] = 1.0
    cell = np.repeat([128, 130], 8).astype(np.uint16)
    shade = np.ones(16, np.float32)
    normals = np.zeros((16, 3), np.float32)
    layer = model.Layer("muscles", V.astype(np.float32), normals, model.uv_for(cell, shade), joints, weights,
                        F.astype(np.uint32), cell, shade)  # fmt: skip
    contacts = verify.Contacts(model.Model(sk, {"muscles": layer}, []))
    assert len(contacts.a) == 8  # the four corners of each of the two faces that touch
    rest = np.tile([0.0, 0.0, 0.0, 1.0], (3, 1))
    assert not contacts.crossed(rest).any()
    turned = rest.copy()
    turned[1] = pose.quat((0, 0, 1), 4)  # tips the second column into the first above the joint
    assert (contacts.crossed(turned) > verify.CROSSING).sum() >= 2
