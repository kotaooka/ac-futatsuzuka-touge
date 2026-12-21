from PIL import Image, ImageDraw, ImageFont

YELLOW, INK, WHITE, RED, BLUE = (228, 178, 30), (26, 26, 28), (226, 226, 220), (196, 34, 34), (28, 66, 150)
BROWN, ZINC = (46, 34, 30), (176, 178, 176)
TURNED = "ー〜"
RAISED = "、。"


def write(image, face_file, text, x, y, high, ink, upright=True, width=None):
    draw = ImageDraw.Draw(image)
    face = ImageFont.truetype(str(face_file), high)
    if not upright:
        long = draw.textlength(text, font=face)
        if width and long > width:
            strip = Image.new("L", (int(long) + 8, int(high * 1.4)))
            ImageDraw.Draw(strip).text((4, high * 0.7), text, font=face, fill=255, anchor="lm")
            strip = strip.resize((int(width), strip.height), Image.LANCZOS)
            image.paste(Image.new("RGB", strip.size, ink), (int(x - width / 2), int(y - high * 0.7)), strip)
        else:
            draw.text((x, y), text, font=face, fill=ink, anchor="mm")
        return
    for i, letter in enumerate(text):
        at = y + (i + 0.5) * high * 1.03
        if letter in TURNED:
            draw.line([(x, at - high * 0.36), (x, at + high * 0.36)], fill=ink, width=max(high // 8, 2))
        elif letter in RAISED:
            draw.text((x + high * 0.55, at - high * 0.55), letter, font=face, fill=ink, anchor="mm")
        else:
            draw.text((x, at), letter, font=face, fill=ink, anchor="mm")


def plate(font, size, ground, words, edge=None):
    image = Image.new("RGB", size, ground)
    if edge:
        ImageDraw.Draw(image).rectangle([0, 0, size[0] - 1, size[1] - 1], outline=edge, width=max(size[0] // 16, 6))
    for word in words:
        write(image, font, *word[:5], **(word[5] if len(word) > 5 else {}))
    return image


def disc(ground=WHITE, rim=RED):
    image = Image.new("RGB", (512, 512), ground)
    draw = ImageDraw.Draw(image)
    draw.ellipse([8, 8, 503, 503], fill=rim)
    draw.ellipse([64, 64, 447, 447], fill=ground)
    return image, draw


def discs(font):
    out = {}
    out["limit"], draw = disc()
    draw.text((256, 250), "30", font=ImageFont.truetype(str(font), 270), fill=BLUE, anchor="mm")
    out["nopass"], draw = disc()
    draw.line([(185, 410), (185, 170)], fill=BLUE, width=30)
    draw.polygon([(185, 100), (145, 190), (225, 190)], fill=BLUE)
    draw.line([(300, 410), (300, 330), (225, 250)], fill=BLUE, width=30, joint="curve")
    draw.line([(118, 118), (394, 394)], fill=RED, width=44)
    out["nopark"] = Image.new("RGB", (512, 512), RED)
    draw = ImageDraw.Draw(out["nopark"])
    draw.ellipse([60, 60, 451, 451], fill=BLUE)
    draw.line([(118, 118), (394, 394)], fill=RED, width=52)
    out["end"] = Image.new("RGB", (512, 512), WHITE)
    draw = ImageDraw.Draw(out["end"])
    draw.ellipse([14, 14, 497, 497], outline=BLUE, width=14)
    draw.line([(196, 440), (316, 72)], fill=BLUE, width=84)
    return out


def dumped(font):
    image = Image.new("RGB", (512, 1024), WHITE)
    draw = ImageDraw.Draw(image)
    draw.rectangle([16, 16, 495, 560], fill=(38, 60, 120))
    draw.rectangle([16, 440, 495, 560], fill=(70, 96, 62))
    draw.ellipse([380, 50, 450, 120], fill=(240, 214, 90))
    draw.ellipse([358, 44, 426, 112], fill=(38, 60, 120))
    for x, y in ((70, 80), (150, 150), (240, 70), (320, 180), (460, 220)):
        draw.ellipse([x - 5, y - 5, x + 5, y + 5], fill=(240, 236, 200))
    draw.rounded_rectangle([90, 300, 290, 470], 14, fill=(120, 78, 50))
    draw.rounded_rectangle([110, 320, 236, 450], 10, fill=(60, 72, 76))
    for y in (345, 375, 405):
        draw.ellipse([252, y, 274, y + 20], fill=(30, 26, 24))
    draw.polygon([(320, 480), (345, 330), (440, 330), (465, 480)], fill=(150, 150, 146))
    draw.rectangle([340, 312, 446, 334], fill=(120, 120, 118))
    draw.line([(60, 540), (452, 270)], fill=RED, width=22)
    write(image, font, "不法投棄禁止", 256, 650, 82, RED, upright=False, width=470)
    write(image, font, "ごみを捨てないでください", 256, 770, 40, INK, upright=False, width=440)
    write(image, font, "日の出町", 256, 890, 84, INK, upright=False)
    return image


def boards(font):
    out = discs(font)
    flat = {"upright": False}
    out["zando"] = plate(font, (256, 1024), YELLOW, [("残土埋立反対！", 128, 60, 124, INK)])
    out["large"] = plate(font, (512, 1024), YELLOW, [
        ("1.4km先", 256, 90, 96, INK, flat), ("構内道路につき", 256, 210, 80, INK, {**flat, "width": 460}),
        ("大型車両", 256, 440, 116, RED, {**flat, "width": 470}), ("通行禁止", 256, 610, 116, RED, {**flat, "width": 470}),
        ("（許可車両を除く）", 256, 800, 60, RED, {**flat, "width": 450})])
    out["banner"] = plate(font, (1024, 256), (226, 176, 58), [
        ("1.4km先構内道路につき", 330, 62, 60, INK, {**flat, "width": 580}), ("（許可車両を除く）", 830, 62, 44, RED, {**flat, "width": 320}),
        ("大型車両通行禁止", 512, 168, 112, RED, {**flat, "width": 900})])
    out["curve"] = plate(font, (256, 1024), (236, 226, 150), [("カーブ", 128, 60, 170, INK), ("注意", 128, 600, 170, RED)], BLUE)
    out["slow"] = plate(font, (512, 1024), WHITE, [("この先福祉施設あり", 366, 50, 100, INK), ("徐行", 150, 60, 150, RED), ("願います", 150, 400, 112, INK)])
    out["camera"] = plate(font, (512, 512), YELLOW, [("防犯カメラ", 256, 170, 92, INK, {**flat, "width": 460}), ("作動中", 256, 330, 128, RED, flat)])
    out["permit"] = plate(font, (512, 1024), BROWN, [("土地の埋め立てには、", 400, 60, 84, WHITE), ("許可が必要です。", 260, 60, 100, WHITE), ("日の出町", 110, 560, 88, WHITE)], WHITE)
    out["dumping"] = dumped(font)
    out["blank"] = plate(font, (256, 256), ZINC, [])
    out["blank_blue"] = plate(font, (256, 512), (196, 204, 210), [], (40, 90, 160))
    care = plate(font, (128, 512), WHITE, [("注意", 64, 200, 116, BLUE)])
    ImageDraw.Draw(care).polygon([(64, 40), (16, 104), (44, 104), (44, 160), (84, 160), (84, 104), (112, 104)], fill=RED)
    out["care"] = care
    for name, words in (("night", "夜間点滅式"), ("apart", "歩車分離式")):
        out[name] = plate(font, (256, 1024), WHITE, [(words, 128, 60, 172, BLUE)])
    out["push"] = plate(font, (512, 128), WHITE, [("押ボタン式", 256, 64, 84, BLUE, {**flat, "width": 470})])
    out["name"] = plate(font, (1024, 256), WHITE, [("二ツ塚峠", 512, 100, 150, BLUE, flat), ("Futatsuzuka Pass", 512, 212, 54, BLUE, flat)])
    return out
