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
    for _ in range(30):
        grab()
    total = (time.perf_counter() - t0) * 1000
    print(f"total time: {total} ms, average time: {total / 30:.2f} ms")
