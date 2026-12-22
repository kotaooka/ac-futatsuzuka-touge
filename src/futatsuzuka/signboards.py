import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

YELLOW, INK, WHITE, RED, BLUE = (228, 178, 30), (26, 26, 28), (226, 226, 220), (196, 34, 34), (28, 66, 150)
BROWN, ZINC = (46, 34, 30), (176, 178, 176)
STONE, SKY, CRIMSON = (118, 118, 116), (24, 92, 160), (190, 24, 36)
HALL, CEMETERY, GARDEN, HOME, CORPORATION, LANDFILL = "ひのき斎場", "ひのき霊園", "メモリーガーデンパーク", "山の音の家", "山の音会", "谷津沢処分場"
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
    draw.line([(112, 150), (398, 388)], fill=RED, width=44)
    swing = [(262, 404), (318, 346), (326, 292), (304, 240), (282, 196)]
    for colour, wide, grow in ((WHITE, 54, 12), (BLUE, 30, 0)):
        draw.line(swing, fill=colour, width=wide, joint="curve")
        draw.line([(200, 376), (200, 318)], fill=colour, width=wide)
        draw.polygon([(270, 108 - grow), (222 - grow, 200 + grow / 2), (318 + grow, 200 + grow / 2)], fill=colour)
        draw.polygon([(200, 256 - grow), (164 - grow, 326 + grow / 2), (236 + grow, 326 + grow / 2)], fill=colour)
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


def arrow(image, x, y, long):
    ImageDraw.Draw(image).polygon([(x + dx * long, y + dy * long) for dx, dy in ((-0.5, 0), (0, -0.42), (0, -0.17), (0.5, -0.17), (0.5, 0.17), (0, 0.17), (0, 0.42))], fill=CRIMSON)
    return image


def facilities(font):
    flat = {"upright": False}
    out = {}
    out["hall_stand"] = arrow(plate(font, (256, 1024), WHITE, [(HALL, 128, 40, 142, INK)]), 128, 900, 170)
    out["hall_blue"] = plate(font, (512, 256), SKY, [(HALL, 256, 128, 92, WHITE, flat)])
    out["hall_arrow"] = arrow(plate(font, (256, 256), WHITE, []), 128, 128, 190)
    white = plate(font, (512, 256), (236, 238, 236), [(HALL, 290, 120, 84, BLUE, {**flat, "width": 360})], (150, 154, 160))
    ImageDraw.Draw(white).line([(80, 168), (80, 90), (40, 90)], fill=BLUE, width=14)
    ImageDraw.Draw(white).polygon([(22, 90), (52, 66), (52, 114)], fill=BLUE)
    out["hall_white"] = white
    out["hall_400"] = plate(font, (512, 256), (232, 232, 226), [(HALL[-2:] + "400m", 256, 112, 108, RED, {**flat, "width": 440})], (120, 120, 120))
    ImageDraw.Draw(out["hall_400"]).line([(60, 200), (452, 200)], fill=RED, width=12)
    for side, k in (("left", -1), ("right", 1)):
        chevron = Image.new("RGB", (256, 512), (238, 238, 232))
        ImageDraw.Draw(chevron).polygon([(128 + k * x, y) for x, y in ((-70, 80), (10, 80), (90, 256), (10, 432), (-70, 432), (10, 256))], fill=CRIMSON)
        out[f"chevron_{side}"] = chevron
    out["freeze"] = plate(font, (256, 1024), (232, 140, 40), [("凍結", 128, 40, 130, RED), ("スリップ注意", 128, 340, 90, INK)], (200, 110, 30))
    permit = plate(font, (512, 1024), (214, 222, 70), [("大型車両", 330, 70, 104, INK), ("通行禁止", 210, 70, 104, INK), ("（許可車両を除く）", 92, 70, 46, INK)], (60, 160, 70))
    ImageDraw.Draw(permit).rectangle([410, 30, 480, 994], fill=BLUE)
    write(permit, font, "ここから構内道路につき", 445, 60, 66, WHITE)
    out["large_permit"] = permit
    both = Image.new("RGB", (512, 512), (244, 204, 66))
    ImageDraw.Draw(both).polygon([(24, 256), (156, 62), (156, 152), (356, 152), (356, 62), (488, 256), (356, 450), (356, 360), (156, 360), (156, 450)], fill=(232, 60, 50))
    out["arrow_both"] = both
    hall = plate(font, (512, 128), SKY, [(HALL, 200, 64, 66, WHITE, {**flat, "width": 340})], SKY)
    ImageDraw.Draw(hall).rectangle([5, 7, 506, 120], outline=WHITE, width=4)
    ImageDraw.Draw(hall).line([(400, 100), (400, 50), (450, 50)], fill=WHITE, width=12)
    ImageDraw.Draw(hall).polygon([(470, 50), (446, 30), (446, 70)], fill=WHITE)
    out["hall_right"] = hall
    out["road_notice"] = plate(font, (512, 1024), (236, 226, 150), [
        ("400m先", 256, 70, 72, INK, flat), ("構内道路のため", 256, 160, 64, INK, {**flat, "width": 440}), ("8:30〜", 256, 270, 78, RED, flat), ("21:00", 256, 360, 78, RED, flat),
        ("に限り通行可", 256, 450, 64, INK, {**flat, "width": 440}), ("2tを超える", 256, 545, 64, RED, flat), ("積載車・大型バス", 256, 630, 60, RED, {**flat, "width": 450}),
        ("終日通行不可", 256, 715, 64, RED, {**flat, "width": 440}), ("（許可車を除く）", 256, 800, 46, INK, {**flat, "width": 420}), ("日の出町", 256, 930, 66, INK, flat)], (60, 120, 200))
    out["cemetery_stone"] = plate(font, (1024, 512), STONE, [
        ("Memory Garden Park", 512, 130, 54, WHITE, flat), (CEMETERY, 512, 250, 150, WHITE, flat), (GARDEN, 512, 390, 74, WHITE, flat)])
    out["cemetery_plate"] = plate(font, (512, 128), STONE, [(CEMETERY, 256, 64, 92, WHITE, flat)])
    tall = plate(font, (512, 1024), CRIMSON, [(CEMETERY, 256, 100, 100, WHITE, flat), ("新区画", 256, 760, 130, WHITE, flat), ("受付中", 256, 910, 130, WHITE, flat)])
    draw = ImageDraw.Draw(tall)
    draw.rectangle([24, 200, 487, 660], fill=(196, 212, 220))
    draw.polygon([(24, 420), (150, 330), (290, 400), (400, 340), (487, 400), (487, 660), (24, 660)], fill=(84, 118, 70))
    for x in range(60, 470, 92):
        draw.rectangle([x, 520, x + 50, 620], fill=(150, 152, 152))
        draw.rectangle([x - 10, 612, x + 60, 640], fill=(120, 122, 122))
    out["cemetery_board"] = tall
    out["landfill"] = plate(font, (1024, 512), WHITE, [
        ("一般廃棄物の最終処分場", 512, 90, 82, INK, flat), ("種類　不燃物・焼却残渣", 512, 220, 56, INK, flat),
        ("埋立期間　昭和59年4月〜平成10年4月", 512, 320, 56, INK, {**flat, "width": 900}), ("名称　" + LANDFILL, 512, 420, 56, INK, flat)])
    ImageDraw.Draw(out["landfill"]).rectangle([0, 0, 1023, 511], outline=(96, 62, 40), width=20)
    out["landfill_plate"] = plate(font, (128, 512), (66, 62, 56), [(LANDFILL, 64, 28, 74, (206, 200, 186))])
    out["home_plate"] = plate(font, (256, 512), (104, 58, 42), [("社会福祉法人", 70, 34, 36, (226, 214, 196)), (CORPORATION, 70, 290, 36, (226, 214, 196)), (HOME, 172, 40, 84, (236, 226, 210))], (70, 38, 28))
    out["camera_home"] = plate(font, (512, 1024), (236, 196, 40), [("作動中", 150, 110, 150, (60, 40, 20)), ("防犯カメラ", 360, 50, 150, (60, 40, 20)), (HOME, 256, 900, 64, (60, 40, 20), {"upright": False})])
    for name, number in (("parking", "第二"), ("parking3", "第三")):
        out[name] = plate(font, (1024, 512), WHITE, [
            ("社会福祉法人　" + CORPORATION, 512, 75, 74, INK, flat), (HOME + number + "駐車場", 512, 200, 104, INK, {**flat, "width": 960}),
            ("関係者以外の立ち入りを禁ずる", 512, 330, 72, RED, {**flat, "width": 940}), (HOME, 760, 440, 64, INK, flat)])
    return out


def closed(font):
    flat = {"upright": False}
    stop = plate(font, (512, 1303), WHITE, [("車両", 256, 610, 190, RED, flat), ("通行止め", 256, 830, 190, RED, {**flat, "width": 460}), ("CLOSED", 256, 1010, 90, INK, flat)], RED)
    draw = ImageDraw.Draw(stop)
    draw.ellipse([106, 90, 406, 390], fill=RED)
    draw.ellipse([146, 130, 366, 350], fill=WHITE)
    draw.line([(170, 154), (342, 326)], fill=RED, width=40)
    works = plate(font, (512, 1303), YELLOW, [("工事中", 256, 330, 160, INK, flat), ("この先", 256, 560, 120, INK, flat), ("通り抜け", 256, 730, 110, INK, {**flat, "width": 450}), ("できません", 256, 880, 110, INK, {**flat, "width": 450})])
    draw = ImageDraw.Draw(works)
    for top in (0, 1123):
        draw.rectangle([0, top, 511, top + 180], fill=YELLOW)
        for x in range(-180, 512, 128):
            draw.polygon([(x, top + 180), (x + 180, top), (x + 244, top), (x + 64, top + 180)], fill=INK)
    return {name: image.resize((512, 1024), Image.LANCZOS) for name, image in (("closed", stop), ("works", works))}


def concrete():
    rng = np.random.default_rng(7)
    grain = rng.normal(0, 1, (512, 128))
    grain = np.asarray(Image.fromarray(((grain - grain.min()) / np.ptp(grain) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2)), float)
    tone = 150 + (grain - grain.mean()) * 0.9 + np.linspace(0, -18, 512)[:, None]
    image = Image.fromarray(np.clip(np.stack([tone, tone, tone * 0.97], -1), 0, 255).astype(np.uint8))
    ImageDraw.Draw(image).line([(0, 470), (127, 470)], fill=(118, 118, 114), width=3)
    return image


def faded(font):
    image = plate(font, (256, 512), (214, 212, 202), [("ゴミを", 128, 110, 50, (150, 156, 170), {"upright": False}), ("捨てないで", 128, 190, 50, (150, 156, 170), {"upright": False, "width": 220}), ("ください", 128, 270, 50, (150, 156, 170), {"upright": False}), ("不法投棄禁止", 128, 380, 40, (196, 150, 146), {"upright": False, "width": 210})])
    image = image.filter(ImageFilter.GaussianBlur(5))
    draw = ImageDraw.Draw(image)
    for x, long, tone in ((30, 300, (170, 150, 120)), (96, 180, (184, 170, 150)), (178, 420, (160, 140, 112)), (226, 240, (180, 164, 140))):
        draw.line([(x, 0), (x + 4, long)], fill=tone, width=3)
    draw.rectangle([0, 0, 255, 511], outline=(150, 150, 146), width=6)
    return image


def boards(font):
    out = {**discs(font), **facilities(font), **closed(font)}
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
    out["slow"] = plate(font, (512, 1024), WHITE, [("この先福祉施設あり", 366, 50, 100, INK), ("徐行", 150, 60, 150, RED), ("願います", 170, 390, 96, INK), (HOME, 56, 560, 80, INK)])
    out["camera"] = plate(font, (512, 512), YELLOW, [("防犯カメラ", 256, 170, 92, INK, {**flat, "width": 460}), ("作動中", 256, 310, 128, RED, flat), (HOME, 256, 440, 52, INK, flat)])
    out["permit"] = plate(font, (512, 1024), BROWN, [("土地の埋め立てには、", 400, 60, 84, WHITE), ("許可が必要です。", 260, 60, 100, WHITE), ("日の出町", 110, 560, 88, WHITE)], WHITE)
    out["dumping"] = dumped(font)
    out["keep_out"] = plate(font, (512, 1024), YELLOW, [("関係者以外", 256, 260, 96, INK, {**flat, "width": 460}), ("立入禁止", 256, 520, 120, RED, {**flat, "width": 470}), ("場内は徐行", 256, 820, 80, INK, {**flat, "width": 440})], INK)
    out["slow_in"] = plate(font, (512, 1024), WHITE, [("徐行", 256, 320, 180, RED, flat), ("SLOW", 256, 620, 110, INK, flat), ("出入口", 256, 860, 96, INK, flat)], (40, 120, 70))
    out["road_closed"] = plate(font, (256, 1024), YELLOW, [("この先", 128, 50, 110, INK), ("通行止", 128, 460, 150, RED)], INK)
    out["blank"] = plate(font, (256, 256), ZINC, [])
    out["notice_blue"] = plate(font, (256, 512), WHITE, [("不法投棄禁止", 128, 120, 52, RED, {"upright": False, "width": 200}), ("ゴミを", 128, 250, 46, BLUE, {"upright": False}), ("捨てないで", 128, 320, 46, BLUE, {"upright": False, "width": 200}), ("ください", 128, 390, 46, BLUE, {"upright": False})], (40, 90, 160))
    out["faded"] = faded(font)
    out["concrete"] = concrete()
    care = plate(font, (128, 512), WHITE, [("注意", 64, 200, 116, BLUE)])
    ImageDraw.Draw(care).polygon([(64, 40), (16, 104), (44, 104), (44, 160), (84, 160), (84, 104), (112, 104)], fill=RED)
    out["care"] = care
    for name, words in (("night", "夜間点滅式"), ("apart", "歩車分離式")):
        out[name] = plate(font, (256, 1024), WHITE, [(words, 128, 60, 172, BLUE)])
    out["push"] = plate(font, (128, 512), WHITE, [("押ボタン式", 64, 34, 84, BLUE)], BLUE)
    out["name"] = plate(font, (1024, 256), WHITE, [("二ツ塚峠", 512, 100, 150, BLUE, flat), ("Futatsuzuka Pass", 512, 212, 54, BLUE, flat)])
    return out
