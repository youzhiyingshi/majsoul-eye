from PIL import ImageGrab
import time

def grab():
    return ImageGrab.grab(all_screens=False).convert('RGB')


def grab_rect(box):
    return ImageGrab.grab(bbox=box, all_screens=False).convert('RGB')


if __name__ == "__main__":
    img1 = grab()
    img2 = grab_rect((100,100,200,200))
    print(img1.size)
    print(img2.size)
    img1.save("out/debug1.png")
    img2.save("out/debug2.png")
    t0 = time.perf_counter()
    pre = t0
    maxt = 0
    for _ in range(30):
        maxt = max(maxt, time.perf_counter() - pre)
        pre = time.perf_counter()
        grab()
    total = (time.perf_counter() - t0) * 1000
    maxt = maxt * 1000
    print(f"30帧总时间: {total:.2f} ms, 每帧平均: {total / 30:.2f} ms")
    print(f"最慢的一帧: {maxt:.2f} ms")
