"""The overhead image of SimAlphaGardenWrapper.get_canopy_image, drawn on a figure that is used again."""
import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402


class Painter:
    def __init__(self):
        self.fig, self.ax = plt.subplots()
        self.ax.set_xlim(0, 149)
        self.ax.set_ylim(0, 149)
        self.ax.set_aspect('equal')
        self.ax.axis('off')
        self.ax.invert_yaxis()
        box = self.fig.get_tightbbox(self.fig.canvas.get_renderer()).padded(0.02)
        self.box = box

    def __call__(self, plants):
        """plants: record array of fastgarden.Garden. Returns 373 x 373 x 3, RGB."""
        import io
        shapes = []
        for i in np.argsort(plants['height'], kind='stable'):
            p = plants[i]
            shapes.append(self.ax.add_artist(
                plt.Circle((p['col'], p['row']), p['radius'], color=tuple(np.clip(p['color'], 0, None)))))
        buf = io.BytesIO()
        self.fig.savefig(buf, format='rgba', dpi=100, bbox_inches=self.box)
        for s in shapes:
            s.remove()
        return np.frombuffer(buf.getvalue(), np.uint8).reshape(373, 373, 4)[..., :3]
