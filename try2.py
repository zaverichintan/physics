import matplotlib.pyplot as plt


# from matplotlib.patches import Rectangle

class Annotate(object):
    x0 = None
    y0 = None
    x1 = None
    y1 = None

    def __init__(self):
        self.ax = plt.gca()
        # self.rect = Rectangle((0,0), 1, 1)

        # self.ax.add_patch(self.rect)
        self.ax.figure.canvas.mpl_connect('button_press_event', self.on_press)
        self.ax.figure.canvas.mpl_connect('button_release_event', self.on_release)

    def on_press(self, event):
        print 'press'
        x0 = event.xdata
        y0 = event.ydata
        # return x0,y0

    def on_release(self, event):
        print 'release'
        x1 = event.xdata
        y1 = event.ydata
        # self.rect.set_width(self.x1 - self.x0)
        # self.rect.set_height(self.y1 - self.y0)
        # self.rect.set_xy((self.x0, self.y0))
        # self.ax.figure.canvas.draw()
        # print x1,y1
        self.calculate()

    def calculate(self):
        print "calculate"


a = Annotate()
x0, y0, x1, y1 = a.x0, a.y0, a.x1, a.y1
# print x0, y0, x1, y1
plt.show()