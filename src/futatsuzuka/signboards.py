import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from . import (
    corners,
    crossroads,
    fittings,
    lumber,
    premises,
    premium,
    station,
    wayside_d,
    wayside_e,
    wayside_f,
    wayside_g,
)
from .crossing import SHAPES, TIP

YELLOW, INK, WHITE, RED, BLUE = (228, 178, 30), (26, 26, 28), (226, 226, 220), (196, 34, 34), (28, 66, 150)
BROWN, ZINC = (46, 34, 30), (176, 178, 176)
STONE, SKY, CRIMSON = (118, 118, 116), (24, 92, 160), (190, 24, 36)
LEMON = (236, 226, 62)
HALL, CEMETERY, GARDEN, HOME, CORPORATION, LANDFILL = "ひのき斎場", "ひのき霊園", "メモリーガーデンパーク", "山の音の家", "山の音会", "谷津沢処分場"
STORE = "エイト‐イレブン"
TURNED = "ー〜"
PLACES = (("kayakubo", "かやくぼ", "Kayakubo"), ("tamanouchi", "玉の内", "Tamanouchi"), ("sakamoto", "坂本", "Sakamoto"), ("nishihirai", "西平井", "Nishihirai"), ("bunkanomori", "文化の森入口", "Bunkanomori"))
RAISED = "、。"


KIN = {"plain": "ZenKakuGothicNew-Medium.ttf", "bold": "ZenKakuGothicNew-Bold.ttf", "black": "MPLUS1p-Black.ttf", "pop": "MochiyPopOne-Regular.ttf", "brush": "YujiBoku-Regular.ttf", "narrow": "ArchivoNarrow[wght].ttf", "round": "MPLUSRounded1c-Regular.ttf"}


def kin(font, style):
    return font.parent / KIN[style]


def fitted(image, font, text, x, y, high, ink, width=None, rims=(), slant=0.0):
    face = ImageFont.truetype(str(font), high)
    if font.name.endswith("[wght].ttf"):
        face.set_variation_by_axes([700])
    left, top, right, low = face.getbbox(text)
    pad = max([wide for wide, _ in rims], default=0) + 4
    size = (right - left + 2 * pad, low - top + 2 * pad)
    long = size[0] if width is None else min(size[0], int(width))
    for wide, colour in (*rims, (0, ink)):
        mask = Image.new("L", size)
        ImageDraw.Draw(mask).text((pad - left, pad - top), text, font=face, fill=255, stroke_width=wide, stroke_fill=255)
        if slant:
            mask = mask.transform(size, Image.AFFINE, (1, slant, -slant * size[1] / 2, 0, 1, 0), Image.BICUBIC)
        mask = mask.resize((long, size[1]), Image.LANCZOS)
        image.paste(Image.new("RGB", mask.size, colour), (int(x - long / 2), int(y - size[1] / 2)), mask)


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


def entrance(font):
    flat = {"upright": False}
    image = Image.new("RGB", (640, 1120), WHITE)
    draw = ImageDraw.Draw(image)
    for (top, bottom), ground in (((0, 330), (28, 126, 80)), ((330, 372), WHITE), ((372, 700), (238, 238, 232)), ((700, 850), (34, 104, 178)), ((850, 1000), (24, 74, 58)), ((1000, 1120), (34, 104, 178))):
        draw.rectangle([0, top, 639, bottom], fill=ground)
    for text, y, high, ink, wide in (
        ("記念碑入口", 100, 128, WHITE, 560), ("The Peace Monument", 220, 54, WHITE, 540), ("ひのき野町", 290, 44, WHITE, 300), ("ENTER", 352, 40, CRIMSON, 200),
        ("特別養護老人ホーム", 430, 42, INK, 400), ("ひのきの里", 508, 84, (24, 110, 100), 430), ("在宅サービスセンター", 590, 38, INK, 400), ("ひのき野 ひだまり", 650, 52, (24, 110, 100), 440),
        ("ひのき野町立", 738, 36, WHITE, 240), ("ひのき野中学校", 800, 74, WHITE, 580), ("想い出を語る杜", 882, 34, (200, 206, 170), 300), (HALL, 942, 82, (240, 238, 210), 420)):
        write(image, font, text, 320, y, high, ink, **flat, width=wide)
    write(image, font, "入 口", 430, 1060, 82, WHITE, **flat)
    draw.rounded_rectangle([12, 382, 627, 690], 26, outline=(226, 120, 60), width=8)
    draw.ellipse([92, 1012, 188, 1108], fill=WHITE)
    draw.polygon([(104, 1048), (138, 1048), (138, 1026), (178, 1060), (138, 1094), (138, 1072), (104, 1072)], fill=CRIMSON)
    for y in (330, 372, 700, 850, 1000):
        draw.line([(0, y), (639, y)], fill=(210, 212, 210), width=4)
    return image.resize((512, 1024), Image.LANCZOS)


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
    ahead = plate(font, (512, 1280), LEMON, [("大型車両通行禁止", 208, 78, 116, INK), ("（許可車両を除く）", 92, 370, 74, INK)])
    ImageDraw.Draw(ahead).polygon([(370, 58), (282, 196), (312, 196), (312, 1080), (428, 1080), (428, 196), (458, 196)], fill=BLUE)
    write(ahead, font, "700m先構内道路につき", 370, 150, 73, WHITE)
    write(ahead, font, "日　の　出　町", 256, 1136, 34, INK, upright=False)
    write(ahead, font, "ご理解とご協力をお願いします", 256, 1188, 32, INK, upright=False, width=440)
    write(ahead, font, "通り抜けの車は徐行してください", 256, 1238, 32, INK, upright=False, width=440)
    out["yard_ahead"] = ahead
    out["school_way"] = plate(font, (512, 1120), LEMON, [("通学路あります", 368, 40, 142, BLUE), ("速度を落として下さい", 150, 40, 100, CRIMSON)])
    out["walk_care"] = plate(font, (512, 1120), LEMON, [
        ("歩行者に注意", 256, 90, 68, INK, {**flat, "width": 420}), ("この先カーブ", 256, 190, 68, INK, {**flat, "width": 420}), ("歩く人・自転車が", 256, 420, 60, CRIMSON, {**flat, "width": 430}),
        ("通ります", 256, 510, 70, CRIMSON, flat), ("ゆっくり", 256, 620, 96, CRIMSON, flat), ("走ってください", 256, 730, 62, CRIMSON, {**flat, "width": 430}), ("日の出町", 256, 960, 56, INK, flat)])
    for name in ("yard_ahead", "school_way", "walk_care"):
        out[name] = out[name].resize((512, 1024), Image.LANCZOS)
    out["way_in"] = entrance(font)
    home = plate(font, (1024, 805), (240, 240, 236), [
        ("社会福祉法人 ひのき会", 512, 74, 62, WHITE, flat), ("特別養護老人ホーム", 512, 214, 66, INK, flat), ("ひのきの里", 512, 350, 140, (24, 110, 100), flat),
        ("デイサービスセンター ひだまり", 512, 510, 58, INK, {**flat, "width": 860}), ("居宅介護支援・訪問介護", 512, 604, 50, INK, flat), ("ご面会の方は受付へお越しください", 512, 716, 46, (90, 90, 90), {**flat, "width": 860})])
    under = Image.new("RGB", (1024, 805), (214, 92, 52))
    under.paste(home.crop((0, 140, 1024, 805)), (0, 140))
    write(under, font, "社会福祉法人 ひのき会", 512, 72, 62, WHITE, upright=False)
    out["care_home"] = under.resize((1024, 1024), Image.LANCZOS)
    hill = plate(font, (1024, 688), (30, 128, 84), [
        ("ひのき野の丘に広がる", 512, 90, 62, WHITE, flat), (CEMETERY, 512, 240, 168, (240, 236, 200), {**flat, "width": 880}), ("ご案内所はこの先 700m", 512, 420, 66, WHITE, flat),
        ("見学受付中", 512, 560, 96, (246, 226, 90), {**flat, "width": 700})])
    ImageDraw.Draw(hill).rectangle([10, 10, 1013, 677], outline=WHITE, width=10)
    out["hill_green"] = hill.resize((1024, 512), Image.LANCZOS)
    out["yard_pale"] = plate(font, (512, 1024), (222, 224, 160), [
        ("ここから", 256, 80, 84, INK, flat), ("構内道路のため", 256, 180, 66, INK, {**flat, "width": 460}), ("夜間は", 256, 320, 60, RED, flat),
        ("通り抜けできない", 256, 420, 60, RED, {**flat, "width": 460}), ("ことがあります", 256, 510, 60, RED, {**flat, "width": 460}),
        ("大型車・大型バス", 256, 660, 58, RED, {**flat, "width": 460}), ("通行禁止", 256, 750, 70, RED, flat), ("日の出町", 256, 920, 58, BLUE, flat)], (96, 160, 90))
    out["yard_banner"] = plate(font, (1024, 512), (238, 206, 96), [
        ("ここから構内道路につき", 512, 110, 80, (150, 92, 40), {**flat, "width": 940}), ("大型車両通行禁止", 512, 250, 116, (214, 84, 40), {**flat, "width": 960}),
        ("（許可車両を除く）", 512, 400, 84, (214, 84, 40), {**flat, "width": 800})], (238, 206, 96))
    out["memorial"] = plate(font, (1024, 1024), WHITE, [("記念碑", 512, 210, 190, (40, 50, 90), flat), ("仮 駐 車 場", 512, 500, 130, (40, 50, 90), flat), ("日の出町", 512, 850, 80, (40, 50, 90), flat)], (40, 66, 140))
    out["slogan"] = plate(font, (512, 2048), (226, 232, 150), [("みどりと水の町", 256, 240, 210, (70, 130, 50))], (150, 190, 60))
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


def upright(image, font, text, x, top, low, high, ink, wide=None, heavy=0):
    step = (low - top) / len(text)
    for k, letter in enumerate(text):
        fitted(image, font, letter, x, top + step * (k + 0.5), high, ink, wide, ((heavy, ink),) if heavy else ())


def barred(draw, x, y, r):
    draw.ellipse([x - r, y - r, x + r, y + r], fill=PLACARD, outline=SIGNAL_RED, width=max(int(r * 0.03), 2))
    a, b = r * 0.93, r * 0.68
    draw.ellipse([x - a, y - a, x + a, y + a], fill=SIGNAL_RED)
    draw.ellipse([x - b, y - b, x + b, y + b], fill=PLACARD)
    k = (a + b) / 2 * 2**-0.5
    draw.line([(x - k, y - k), (x + k, y + k)], fill=SIGNAL_RED, width=int(a - b))


PLACARD, SIGNAL_RED, SIGNAL_BLUE, FLUOR, REPAIR_BLUE = (232, 233, 230), (206, 30, 28), (34, 52, 132), (212, 226, 32), (0, 74, 158)


def placard(font, words, left, right):
    image = Image.new("RGB", (1100, 2800), PLACARD)
    draw = ImageDraw.Draw(image)
    draw.rectangle([30, 30, 1069, 2769], outline=SIGNAL_RED, width=26)
    draw.line([(30, 2440), (1069, 2440)], fill=SIGNAL_RED, width=22)
    barred(draw, 550, 400, 330)
    upright(image, font, words, 550, 800, 2390, 330, SIGNAL_RED, 330, 2)
    upright(image, font, right, 890, 780, 780 + 172 * len(right), 160, SIGNAL_BLUE)
    upright(image, font, left, 210, 2380 - 172 * len(left), 2380, 160, SIGNAL_BLUE)
    return image.resize((512, 1024), Image.LANCZOS)


def slim(font, black):
    image = Image.new("RGB", (550, 2600), FLUOR)
    draw = ImageDraw.Draw(image)
    draw.rectangle([50, 60, 499, 330], outline=INK, width=14)
    fitted(image, black, "ご迷惑を", 275, 142, 96, INK, 400)
    fitted(image, black, "おかけします", 275, 250, 96, INK, 410)
    upright(image, black, "この先", 275, 380, 920, 170, INK, 170)
    upright(image, black, "工事中", 275, 980, 2350, 410, INK, 410)
    draw.rectangle([40, 2400, 509, 2500], fill=INK)
    fitted(image, black, "UNDER CONSTRUCTION", 275, 2450, 60, FLUOR, 430)
    return image.resize((256, 1024), Image.LANCZOS)


def fold(way):
    image = Image.new("RGB", (2048, 1024), SIGNAL_RED)
    draw = ImageDraw.Draw(image)
    tip, wings, r = (290, 512), ((790, 200), (790, 824)), 62
    for wing in wings:
        draw.line([tip, wing], fill=PLACARD, width=2 * r)
        draw.ellipse([wing[0] - r, wing[1] - r, wing[0] + r, wing[1] + r], fill=PLACARD)
    draw.ellipse([tip[0] - r, tip[1] - r, tip[0] + r, tip[1] + r], fill=PLACARD)
    draw.polygon([tip, (842, 234), (744, 385), (744, 639), (842, 790)], fill=PLACARD)
    draw.rectangle([740, 385, 1690, 639], fill=PLACARD)
    for x in (120, 1928):
        draw.rounded_rectangle([x - 32, 390, x + 32, 634], 32, fill=(196, 198, 196))
    image = image.resize((512, 256), Image.LANCZOS)
    return image if way == "left" else image.transpose(Image.FLIP_LEFT_RIGHT)


def repair(font, bold, black):
    image = Image.new("RGB", (1600, 2040), PLACARD)
    draw = ImageDraw.Draw(image)
    draw.rectangle([18, 18, 1581, 2021], outline=INK, width=16)
    draw.rectangle([48, 48, 1551, 210], fill=REPAIR_BLUE)
    fitted(image, black, "ご迷惑をおかけします", 800, 129, 128, PLACARD, 1360)
    fitted(image, black, "舗装の傷みを", 800, 420, 220, REPAIR_BLUE, 1300)
    fitted(image, black, "なおしています", 800, 700, 200, REPAIR_BLUE, 1240)
    draw.rectangle([90, 860, 1509, 1250], outline=REPAIR_BLUE, width=14)
    fitted(image, black, "３月３１日まで", 800, 960, 124, REPAIR_BLUE, 1200)
    fitted(image, black, "時間帯　9：00～17：00", 800, 1145, 124, REPAIR_BLUE, 1240)
    draw.rounded_rectangle([90, 1310, 1509, 1470], 80, fill=REPAIR_BLUE)
    fitted(image, black, "舗装補修工事", 800, 1390, 116, PLACARD, 900)
    for y, head, name in ((1610, "発注者", "道路管理事務所"), (1810, "施工者", "峠道舗装工業株式会社")):
        fitted(image, bold, head, 260, y, 100, INK, 300)
        fitted(image, bold, name, 990, y, 100, INK, 980)
    return image.resize((1024, 1024), Image.LANCZOS)


def closed(font):
    return {"fold_left": fold("left"), "fold_right": fold("right"), "closed": placard(font, "車両通行止", "ご協力ください", "工事中につき"), "works": slim(font, kin(font, "black")), "repair": repair(font, kin(font, "bold"), kin(font, "black")), "road_closed": placard(font, "車両通行止", "ご協力ください", "この先")}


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


def adverts(font):
    out, flat = {}, {"upright": False}
    plain, bold, black, brush = (kin(font, style) for style in ("plain", "bold", "black", "brush"))
    sun, sea, leaf, red = (240, 214, 30), (30, 42, 96), (66, 184, 78), (214, 34, 44)
    teeth = Image.new("RGB", (1024, 512), sun)
    draw = ImageDraw.Draw(teeth)
    draw.ellipse([60, 110, 210, 300], fill=WHITE)
    draw.ellipse([170, 110, 320, 300], fill=WHITE)
    draw.polygon([(62, 220), (318, 220), (286, 420), (240, 430), (190, 320), (140, 430), (94, 420)], fill=WHITE)
    fitted(teeth, black, "おまかせを!!", 690, 92, 118, red, 600, [(16, WHITE)], 0.12)
    fitted(teeth, black, "あおぞら歯科", 680, 250, 128, INK, 620)
    fitted(teeth, black, "歯の健診", 680, 416, 142, INK, 620)
    out["ad_teeth"] = teeth
    paint = Image.new("RGB", (1024, 512), WHITE)
    draw = ImageDraw.Draw(paint)
    draw.rectangle([0, 0, 1024, 282], fill=(216, 40, 36))
    draw.rectangle([0, 0, 96, 282], fill=INK)
    write(paint, black, "地元の店", 48, 20, 58, WHITE)
    draw.rounded_rectangle([116, 14, 420, 76], 28, fill=WHITE)
    fitted(paint, black, "職人のいる", 268, 45, 44, INK, 270)
    fitted(paint, black, "外壁・屋根塗装", 512, 178, 158, (250, 224, 40), 800, [(16, INK)])
    write(paint, black, "専門店", 966, 62, 66, WHITE)
    fitted(paint, bold, "ハウスアシスト", 420, 364, 124, INK, 780)
    fitted(paint, black, "お見積り無料", 330, 466, 60, red, 560)
    draw.ellipse([850, 350, 960, 460], fill=(236, 150, 40))
    draw.polygon([(836, 380), (905, 318), (974, 380)], fill=red)
    out["ad_paint"] = paint
    grey = (84, 92, 92)
    clinic = Image.new("RGB", (512, 1024), (238, 242, 240))
    draw = ImageDraw.Draw(clinic)
    for k, colour in enumerate(((60, 178, 92), (36, 150, 126), (112, 200, 96), (30, 132, 112), (72, 186, 110))):
        draw.pieslice([126, 40, 386, 300], 180 + k * 36, 214 + k * 36, fill=colour)
    draw.pieslice([206, 120, 306, 220], 180, 360, fill=(238, 242, 240))
    fitted(clinic, kin(font, "narrow"), "YAMA CLINIC", 256, 208, 44, leaf)
    fitted(clinic, plain, "やまの内科", 256, 360, 84, grey, 400)
    fitted(clinic, plain, "クリニック", 256, 460, 84, grey, 400)
    for k, words in enumerate(("【診療科目】", "内科／外科", "小児科／皮膚科", "在宅診療")):
        fitted(clinic, plain, words, 256, 574 + k * 58, 38, grey, 380)
    draw.rectangle([0, 838, 512, 1024], fill=leaf)
    draw.polygon([(40, 930), (124, 872), (124, 910), (196, 910), (196, 950), (124, 950), (124, 988)], fill=WHITE)
    fitted(clinic, bold, "この信号", 350, 890, 66, WHITE)
    fitted(clinic, bold, "左　へ", 350, 972, 66, WHITE)
    for x in (0, 494):
        draw.rectangle([x, 0, x + 18, 1024], fill=(50, 160, 78))
    out["ad_clinic"] = clinic
    stone = Image.new("RGB", (1024, 1024), WHITE)
    draw = ImageDraw.Draw(stone)
    fitted(stone, black, "墓石・記念碑・灯籠・外柵工事", 512, 128, 120, sea, 980)
    draw.rectangle([0, 262, 1024, 662], fill=sea)
    draw.ellipse([30, 360, 236, 566], outline=WHITE, width=14)
    fitted(stone, brush, "山", 133, 462, 130, WHITE)
    fitted(stone, brush, "山の石材店", 630, 462, 250, WHITE, 740, [(5, WHITE)])
    fitted(stone, bold, "展示場：この先右側", 512, 752, 88, INK, 940)
    fitted(stone, black, "ご相談ください", 380, 900, 130, red, 700)
    draw.rectangle([760, 820, 1000, 990], fill=(240, 214, 120))
    draw.line([(780, 960), (860, 890), (980, 850)], fill=red, width=12)
    out["ad_stone"] = stone.resize((512, 512), Image.LANCZOS)
    care = plate(bold, (512, 1024), WHITE, [("みどり病院", 150, 250, 118, sea), ("みどり荘", 380, 250, 118, sea)])
    draw = ImageDraw.Draw(care)
    draw.rectangle([0, 0, 512, 130], fill=(40, 130, 196))
    draw.rectangle([0, 0, 24, 1024], fill=(40, 130, 196))
    draw.rectangle([488, 0, 512, 1024], fill=(40, 130, 196))
    draw.polygon([(150, 150), (100, 205), (200, 205)], fill=(206, 40, 40))
    draw.polygon([(430, 180), (375, 145), (375, 215)], fill=(206, 40, 40))
    out["ad_hospital"] = care
    food = Image.new("RGB", (870, 1024), WHITE)
    ImageDraw.Draw(food).rectangle([0, 540, 870, 1024], fill=(224, 104, 52))
    for words, y, high, ink in (("お食事処", 130, 190, INK), ("車検・整備", 330, 140, (206, 40, 40)), ("この先すぐ", 460, 84, INK), ("山の宿", 720, 230, WHITE), ("日帰り・宴会", 920, 110, WHITE)):
        fitted(food, black, words, 435, y, high, ink, 780)
    food = food.resize((512, 1024), Image.LANCZOS)
    out["ad_food"] = food
    hill = plate(bold, (512, 1024), WHITE, [("ひだまりの丘病院", 256, 260, 88, (190, 50, 50)), ("内科・外科", 120, 420, 40, INK), ("リハビリ", 400, 420, 40, INK)])
    draw = ImageDraw.Draw(hill)
    draw.rectangle([0, 0, 512, 215], fill=(66, 160, 88))
    draw.polygon([(120, 180), (120, 100), (300, 100), (300, 50), (420, 125), (300, 200), (300, 150), (170, 150), (170, 180)], fill=WHITE)
    out["ad_hill"] = hill
    garage = plate(bold, (512, 1024), WHITE, [("くるま整備", 256, 60, 118, (30, 60, 140)), ("この先", 256, 760, 80, INK, flat), ("500 m", 256, 880, 110, (206, 40, 40), flat)], (30, 60, 140))
    out["ad_garage"] = garage
    snack = plate(bold, (512, 1024), (28, 48, 140), [("峠のまんじゅう", 330, 330, 92, WHITE), ("名物", 130, 360, 120, sun)])
    ImageDraw.Draw(snack).rectangle([0, 0, 512, 290], fill=(236, 120, 40))
    ImageDraw.Draw(snack).polygon([(130, 150), (130, 100), (290, 100), (290, 50), (400, 125), (290, 200), (290, 150)], fill=(206, 34, 34))
    write(snack, bold, "この信号", 256, 250, 60, WHITE, upright=False)
    out["ad_snack"] = snack
    out |= wayside(font) | stops(font)
    round_ = Image.new("RGB", (1024, 768), (236, 232, 222))
    pen = ImageDraw.Draw(round_)
    pen.ellipse([262, 60, 762, 560], fill=(196, 44, 40))
    pen.polygon([(512, 30), (430, 120), (512, 104), (594, 120)], fill=(66, 122, 58))
    write(round_, black, "朝採れ市場", 512, 660, 120, (70, 44, 32), upright=False)
    out["market_round"] = round_.resize((1024, 1024), Image.LANCZOS)
    out["tour_board"] = plate(black, (1024, 256), (92, 84, 74), [("峠の町 観光案内所", 512, 128, 96, (28, 24, 20), flat)])
    out["flag_tour"] = plate(black, (256, 1024), (58, 92, 172), [("ようこそ峠の町へ", 128, 100, 96, (245, 246, 250)), ("観光案内", 128, 930, 54, (245, 246, 250), flat)])
    out["flag_safe"] = plate(black, (256, 1024), (214, 226, 150), [("見守りの町", 128, 90, 130, (30, 110, 60)), ("交通安全", 128, 920, 56, (30, 110, 60), flat)])
    return out


def lamps(font, words, cells=(512, 64), pitch=4, size=50, step=50, gap=20):
    grid = Image.new("RGB", cells, (0, 0, 0))
    face = ImageFont.truetype(str(font), 120)
    x = (cells[0] - sum(len(text) for text, _ in words) * step - gap * (len(words) - 1)) / 2
    for text, ink in words:
        for letter in text:
            cell = Image.new("L", (120, 120))
            ImageDraw.Draw(cell).text((60, 60), letter, font=face, fill=255, anchor="mm")
            shape = cell.resize((size, size), Image.BOX).point(lambda value: 255 * (value > 118))
            grid.paste(ink, (round(x + (step - size) / 2), (cells[1] - size) // 2), shape)
            x += step
        x += gap
    dots = np.asarray(grid).repeat(pitch, 0).repeat(pitch, 1)
    y, x = np.indices(dots.shape[:2]) % pitch - (pitch - 1) / 2
    return Image.fromarray(np.where((np.hypot(x, y) < pitch * 0.5)[..., None], dots, 0).astype(np.uint8))


def wayside(font):
    flat, out = {"upright": False}, {}
    bold, black, pop, brush = (kin(font, style) for style in ("bold", "black", "pop", "brush"))
    pink, leaf, navy = (196, 44, 104), (34, 112, 62), (28, 50, 128)
    grave = plate(black, (512, 2048), WHITE, [("たま里山霊園", 256, 90, 270, pink), ("入口", 256, 1840, 130, WHITE, flat)])
    ImageDraw.Draw(grave).rectangle([0, 1740, 511, 1940], fill=leaf)
    write(grave, black, "入口", 256, 1840, 130, WHITE, upright=False)
    out["ad_grave"] = grave
    grill = plate(bold, (1024, 1536), navy, [("お食事処", 512, 900, 180, WHITE, flat), ("みやま亭", 512, 1110, 210, (240, 214, 70), flat), ("手打ちうどん・そば", 512, 1320, 100, WHITE, flat), ("駐車場あります", 512, 1450, 74, WHITE, flat)])
    draw = ImageDraw.Draw(grill)
    draw.rectangle([0, 0, 1024, 470], fill=(236, 196, 40))
    draw.polygon([(190, 235), (330, 110), (330, 185), (800, 185), (800, 285), (330, 285), (330, 360)], fill=RED)
    fitted(grill, black, "この信号を曲がる", 512, 410, 88, RED, 940)
    draw.rectangle([0, 470, 1024, 780], fill=(150, 34, 30))
    for k in range(5):
        draw.ellipse([90 + k * 175, 520, 235 + k * 175, 735], fill=(214, 150, 92), outline=(92, 40, 24), width=8)
        draw.arc([110 + k * 175, 545, 215 + k * 175, 700], 200, 330, fill=(240, 204, 156), width=12)
    out["ad_grill"] = grill
    out["flag_veg"] = plate(black, (256, 1024), navy, [("産直野菜", 128, 70, 190, WHITE), ("この先", 128, 940, 66, (240, 214, 70), flat)])
    out["flag_lunch"] = plate(pop, (256, 1024), (226, 126, 28), [("おべんとう", 128, 60, 170, WHITE)])
    guard = plate(black, (1024, 1536), WHITE, [("守ろうよ", 790, 110, 240, RED), ("みんなの山と川", 480, 90, 185, leaf), ("ごみは持ち帰りましょう", 200, 100, 108, navy)])
    ImageDraw.Draw(guard).rectangle([0, 1420, 1024, 1536], fill=leaf)
    write(guard, bold, "地域の防犯・美化の会", 512, 1478, 78, WHITE, upright=False)
    out["ad_guard"] = guard
    wood = plate(brush, (1024, 768), (74, 46, 32), [("森の広場", 512, 250, 210, (232, 216, 178), flat), ("ハイキングコース", 512, 470, 104, (232, 216, 178), flat), ("入口 →", 512, 630, 104, (232, 216, 178), flat)], (52, 32, 22))
    out["ad_forest"] = wood
    for side, k in (("left", -1), ("right", 1)):
        bend = Image.new("RGB", (384, 512), (216, 108, 34))
        ImageDraw.Draw(bend).polygon([(192 + k * x, y) for x, y in ((-120, 50), (0, 50), (120, 256), (0, 462), (-120, 462), (0, 256))], fill=(236, 226, 206))
        out[f"bend_{side}"] = bend
    rocks = plate(black, (256, 1024), (236, 226, 190), [("落石注意", 128, 330, 158, RED)], (60, 66, 70))
    draw = ImageDraw.Draw(rocks)
    draw.polygon([(128, 60), (226, 158), (128, 256), (30, 158)], fill=(240, 190, 40), outline=INK, width=8)
    draw.polygon([(84, 118), (84, 206), (180, 206)], fill=INK)
    for x, y in ((130, 128), (158, 156)):
        draw.ellipse([x - 13, y - 13, x + 13, y + 13], fill=INK)
    out["rockfall"] = rocks
    cream = (232, 230, 220)
    lumber = plate(bold, (2048, 512), cream, [("無垢の床板・丸太・製材", 1024, 78, 104, (70, 66, 62), flat), ("やさしい多摩の木", 1330, 400, 190, INK, {**flat, "width": 1330})])
    for text, x, colour in (("暮らし", 330, (204, 70, 62)), ("からだ", 800, (92, 164, 200)), ("森に", 1240, leaf)):
        write(lumber, brush, text, x, 226, 150, colour, upright=False)
    out["ad_lumber"] = lumber
    woods = plate(bold, (2048, 512), cream, [("多摩の森を育てる会", 1024, 385, 170, INK, flat)])
    write(woods, brush, "森を守り、木を活かす", 1024, 150, 190, leaf, upright=False)
    out["ad_woods"] = woods
    craft = plate(black, (512, 2048), (206, 40, 48), [("木の家具", 256, 200, 300, INK), ("工房", 256, 1560, 170, WHITE, flat), ("見学できます", 256, 1800, 72, WHITE, flat)], INK)
    out["ad_craft"] = craft
    shop = plate(bold, (512, 1536), WHITE, [("板金・塗装", 256, 90, 190, navy), ("車検", 256, 1250, 150, WHITE, flat)], navy)
    ImageDraw.Draw(shop).rectangle([32, 1150, 480, 1350], fill=RED)
    write(shop, bold, "車検", 256, 1250, 150, WHITE, upright=False)
    out["ad_panel"] = shop
    out["ad_pump"] = plate(bold, (512, 2048), (24, 86, 168), [("みどり水道設備", 256, 160, 236, WHITE)], WHITE)
    tower = plate(bold, (512, 2048), (240, 242, 240), [("やまの内科医院", 256, 350, 196, (62, 68, 72))])
    draw = ImageDraw.Draw(tower)
    draw.pieslice([136, 70, 376, 310], 180, 360, fill=(46, 140, 84))
    draw.ellipse([200, 130, 312, 242], fill=(240, 242, 240))
    draw.rectangle([0, 1840, 512, 2048], fill=(30, 142, 84))
    draw.polygon([(60, 1944), (150, 1880), (150, 1920), (236, 1920), (236, 1968), (150, 1968), (150, 2008)], fill=WHITE)
    draw.rectangle([300, 1874, 440, 2014], fill=(28, 92, 176))
    write(tower, bold, "P", 370, 1944, 120, WHITE, upright=False)
    out["ad_tower"] = tower
    drug = plate(bold, (2048, 1024), WHITE, [("やまびこ薬局", 1024, 170, 200, (46, 140, 84), flat), ("どちらの処方せんも", 1024, 440, 170, (196, 52, 48), flat), ("受け付けます", 1024, 650, 170, (196, 52, 48), flat), ("駐車場あり", 860, 870, 150, (62, 68, 72), flat)])
    draw = ImageDraw.Draw(drug)
    draw.rectangle([8, 8, 2040, 1016], outline=(150, 154, 152), width=16)
    draw.rectangle([1480, 780, 1720, 960], fill=(28, 92, 176))
    write(drug, bold, "P", 1600, 872, 150, WHITE, upright=False)
    out["ad_drug"] = drug
    kei = plate(black, (512, 2048), (24, 74, 160), [("軽自動車", 256, 470, 190, WHITE), ("新車・中古車", 256, 1390, 76, (240, 214, 70), flat), ("車検・整備", 256, 1510, 84, WHITE, flat), ("くるま工房", 256, 1760, 88, INK, flat), ("みのり", 256, 1880, 112, RED, flat)])
    draw = ImageDraw.Draw(kei)
    draw.rectangle([0, 0, 512, 380], fill=WHITE)
    draw.rounded_rectangle([90, 190, 422, 290], 30, fill=RED)
    draw.polygon([(150, 200), (200, 110), (330, 110), (380, 200)], fill=RED)
    draw.polygon([(180, 195), (216, 132), (256, 132), (256, 195)], fill=WHITE)
    draw.polygon([(272, 195), (272, 132), (316, 132), (350, 195)], fill=WHITE)
    for x in (165, 347):
        draw.ellipse([x - 42, 252, x + 42, 336], fill=INK)
        draw.ellipse([x - 18, 276, x + 18, 312], fill=WHITE)
    draw.rectangle([0, 1680, 512, 2048], fill=WHITE)
    write(kei, black, "くるま工房", 256, 1770, 88, INK, upright=False)
    write(kei, black, "みのり", 256, 1910, 140, RED, upright=False)
    out["ad_kei"] = kei
    clinic = plate(bold, (512, 1024), (24, 92, 170), [("さくら歯科", 256, 70, 140, WHITE), ("この先 300 m", 256, 900, 66, (240, 214, 70), flat)])
    out["ad_dental"] = clinic
    care = plate(bold, (1024, 1024), WHITE, [("デイサービス", 512, 250, 140, leaf, flat), ("ひだまりの丘", 512, 480, 156, (214, 110, 30), flat), ("左折 200 m", 512, 800, 120, WHITE, flat)], leaf)
    ImageDraw.Draw(care).rectangle([60, 690, 964, 910], fill=leaf)
    write(care, bold, "左折 200 m", 512, 800, 120, WHITE, upright=False)
    out["ad_care"] = care
    pledge = plate(bold, (512, 1024), WHITE, [("安全運転で", 390, 60, 128, WHITE), ("ゆずり合う道", 256, 60, 118, WHITE), ("坂本の里", 116, 60, 128, WHITE)])
    draw = ImageDraw.Draw(pledge)
    for x in (390, 256, 116):
        draw.rectangle([x - 60, 34, x + 60, 800], fill=(36, 104, 178))
    for words, x in (("安全運転で", 390), ("ゆずり合う道", 256), ("坂本の里", 116)):
        write(pledge, bold, words, x, 60, 108, WHITE)
    write(pledge, bold, "地域の交通安全の会", 256, 910, 50, (36, 104, 178), upright=False)
    out["ad_pledge"] = pledge
    town = Image.new("RGB", (1024, 640), (222, 226, 214))
    draw = ImageDraw.Draw(town)
    draw.polygon([(420, 150), (980, 110), (980, 590), (520, 590)], fill=(226, 156, 96))
    draw.polygon([(44, 150), (420, 150), (520, 590), (44, 590)], fill=(176, 204, 160))
    for points, wide, colour in (([(60, 520), (300, 430), (470, 300), (720, 260), (970, 180)], 20, WHITE), ([(470, 300), (540, 590)], 14, WHITE), ([(60, 260), (240, 300), (420, 420), (640, 470), (970, 520)], 12, (92, 146, 200))):
        draw.line(points, fill=colour, width=wide, joint="curve")
    for x, y in ((300, 430), (470, 300), (720, 260), (640, 470)):
        draw.ellipse([x - 14, y - 14, x + 14, y + 14], fill=RED)
    fitted(town, bold, "坂本周辺の案内図", 512, 84, 76, INK, 900)
    for words, x, y in (("現在地", 560, 350), ("秋川街道", 800, 300), ("川", 860, 460)):
        fitted(town, bold, words, x, y, 40, INK)
    draw.rectangle([0, 0, 1023, 639], outline=(36, 84, 150), width=26)
    out["ad_town"] = town
    out["fire_watch"] = plate(bold, (768, 256), WHITE, [("山火事注意", 384, 128, 128, RED, {**flat, "width": 700})])
    return {key: image.resize([2 ** round(np.log2(side) + 0.1) for side in image.size], Image.LANCZOS) for key, image in out.items()}


def stops(font):
    flat, out = {"upright": False}, {}
    bold, black = kin(font, "bold"), kin(font, "black")
    leaf, navy, grey = (30, 136, 78), (30, 60, 140), (150, 154, 158)

    def table(draw, box, columns, rows, seed):
        rng = np.random.default_rng(seed)
        x0, y0, x1, y1 = box
        draw.rectangle(box, outline=grey, width=3)
        for k in range(1, columns):
            draw.line([(x0 + (x1 - x0) * k / columns, y0), (x0 + (x1 - x0) * k / columns, y1)], fill=grey, width=2)
        small = ImageFont.truetype(bold, 20)
        for j in range(rows):
            y = y0 + (y1 - y0) * (j + 0.5) / rows
            if j:
                draw.line([(x0, y0 + (y1 - y0) * j / rows), (x1, y0 + (y1 - y0) * j / rows)], fill=grey, width=2)
            for k in range(columns):
                if k == 0 or rng.random() < 0.75:
                    draw.text((x0 + (x1 - x0) * (k + 0.5) / columns, y), str(j + 7) if k == 0 else f"{rng.integers(0, 60):02d}", font=small, fill=INK, anchor="mm")

    town = plate(bold, (512, 1280), WHITE, [("コミュニティバス", 256, 60, 54, navy, flat), ("のりば", 256, 124, 40, navy, flat)])
    draw = ImageDraw.Draw(town)
    draw.rounded_rectangle([14, 170, 498, 400], 14, fill=leaf)
    draw.rounded_rectangle([32, 190, 480, 380], 8, fill=WHITE)
    write(town, black, "萱窪会館前", 256, 262, 84, INK, upright=False, width=430)
    write(town, bold, "Kayakubo-Kaikan-Mae", 256, 340, 34, INK, upright=False)
    write(town, bold, "時刻表", 256, 446, 38, INK, upright=False)
    draw.rectangle([40, 480, 472, 512], fill=(248, 214, 110))
    table(draw, [40, 512, 472, 840], 5, 10, 4)
    write(town, bold, "路線図", 256, 894, 34, INK, upright=False)
    path = [(90, 1200), (130, 1060), (240, 1010), (300, 1090), (400, 1040), (430, 960)]
    draw.rectangle([40, 926, 472, 1240], outline=grey, width=3)
    draw.line(path, fill=leaf, width=10, joint="curve")
    for x, y in path:
        draw.ellipse([x - 11, y - 11, x + 11, y + 11], fill=WHITE, outline=(200, 50, 60), width=5)
    out["bus_community"] = town
    line = plate(bold, (512, 1024), WHITE, [])
    draw = ImageDraw.Draw(line)
    draw.rectangle([0, 0, 512, 230], fill=(30, 84, 150))
    write(line, black, "萱窪", 256, 92, 120, WHITE, upright=False)
    write(line, bold, "Kayakubo", 256, 186, 46, WHITE, upright=False)
    draw.rectangle([0, 230, 512, 250], fill=(240, 200, 50))
    write(line, bold, "平日", 140, 296, 40, INK, upright=False)
    write(line, bold, "土曜・休日", 372, 296, 40, INK, upright=False)
    table(draw, [24, 330, 246, 900], 4, 16, 5)
    table(draw, [266, 330, 488, 900], 4, 16, 6)
    write(line, bold, "路線バスのりば", 256, 964, 44, (30, 84, 150), upright=False)
    out["bus_plain"] = line
    head = Image.new("RGB", (512, 512), WHITE)
    draw = ImageDraw.Draw(head)
    draw.ellipse([6, 6, 505, 505], fill=leaf)
    draw.ellipse([40, 40, 471, 471], fill=WHITE)
    draw.rounded_rectangle([140, 130, 372, 330], 26, fill=leaf)
    draw.rectangle([162, 160, 350, 238], fill=WHITE)
    for x in (178, 304):
        draw.ellipse([x, 268, x + 32, 300], fill=WHITE)
        draw.rectangle([x, 330, x + 30, 356], fill=leaf)
    write(head, black, "バス", 256, 412, 84, leaf, upright=False)
    out["bus_head"] = head
    return {key: image.resize([2 ** round(np.log2(side) + 0.1) for side in image.size], Image.LANCZOS) for key, image in out.items()}


def badge(draw, x, y, radius, fill, edge=None):
    turn = np.radians(np.arange(6) * 60)
    draw.polygon([(x + radius * 1.12 * np.cos(v), y + radius * np.sin(v)) for v in turn], fill=fill, outline=edge, width=6)


def ahead(bold, narrow, size=1024):
    blue, green = (16, 92, 186), (0, 112, 78)
    image = Image.new("RGB", (size, size), blue)
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle([10, 10, size - 11, size - 11], 24, outline=WHITE, width=9)
    fitted(image, bold, "福", 130, 160, 150, WHITE, 120)
    fitted(image, bold, "生", 300, 160, 150, WHITE, 120)
    fitted(image, narrow, "Fussa", 215, 282, 104, WHITE, 230)
    draw.rounded_rectangle([414, 76, 984, 312], 16, fill=green, outline=WHITE, width=8)
    draw.rounded_rectangle([444, 122, 580, 266], 14, outline=WHITE, width=8)
    fitted(image, narrow, "C4", 512, 194, 96, WHITE, 104)
    fitted(image, bold, "圏央道", 780, 146, 108, WHITE, 350)
    fitted(image, narrow, "KEN-O EXP", 780, 254, 80, WHITE, 350)
    fitted(image, bold, "八王子", 776, 494, 140, WHITE, 360)
    fitted(image, narrow, "Hachioji", 776, 616, 104, WHITE, 300)
    draw.polygon([(215, 346), (290, 470), (248, 470), (248, 960), (182, 960), (182, 470), (140, 470)], fill=WHITE)
    draw.polygon([(248, 726), (770, 726), (770, 690), (900, 780), (770, 870), (770, 834), (248, 834)], fill=WHITE)
    draw.line([(248, 726), (248, 834)], fill=blue, width=8)
    fitted(image, bold, "山田通り", 460, 780, 76, blue, 330)
    for x, y, number in ((215, 594, "184"), (706, 780, "185")):
        badge(draw, x, y, 74, blue, WHITE)
        fitted(image, narrow, number, x, y, 66, WHITE, 104)
    return image


def streets(font):
    flat, blue, out = {"upright": False}, (22, 92, 190), {}
    bold, narrow = (kin(font, style) for style in ("bold", "narrow"))
    for key, words, roman in PLACES:
        name = Image.new("RGB", (1024, 512), WHITE)
        ImageDraw.Draw(name).rounded_rectangle([26, 26, 997, 485], 26, outline=blue, width=9)
        step = 150 if len(words) > 5 else 215 if len(words) > 3 else 290
        for k, letter in enumerate(words):
            fitted(name, bold, letter, 512 + (k - (len(words) - 1) / 2) * step, 188, min(210, step), blue)
        fitted(name, narrow, roman, 512, 395, 142, blue, 580)
        out[key] = out[f"{key}_tall"] = name
    timed = Image.new("RGB", (256, 256), WHITE)
    ImageDraw.Draw(timed).rectangle([128, 0, 256, 90], fill=blue)
    ImageDraw.Draw(timed).rectangle([0, 90, 128, 180], fill=blue)
    fitted(timed, bold, "時差式", 128, 219, 70, blue, 236)
    out["timed"] = timed
    cycle = Image.new("RGB", (512, 128), WHITE)
    ImageDraw.Draw(cycle).rectangle([5, 5, 506, 122], outline=blue, width=5)
    fitted(cycle, bold, "自転車専用", 256, 64, 92, blue, 460)
    out["cycle"] = cycle
    for key, number, words, roman in (("akigawa", "31", "秋川街道", "Akigawa-kaido Ave."), ("nagatabashi", "184", "永田橋通り", "Nagatabashi-dori Ave."), ("nagatabashi_back", "184", "永田橋通り", "Nagatabashi-dori Ave.")):
        image = Image.new("RGB", (1024, 256), WHITE)
        draw = ImageDraw.Draw(image)
        long, high, *_ = SHAPES[key.removesuffix("_back")]
        a, both = 1024 * TIP * high / long, key == "akigawa"
        left, right = both or key == "nagatabashi", both or key == "nagatabashi_back"
        draw.polygon([(12 + a * left, 9), (1012 - a * right, 9), (1010, 128), (1012 - a * right, 247), (12 + a * left, 247), (14, 128)], fill=blue)
        x0, x1 = (a * 1.22 if left else 64), 1024 - (a * 1.22 if right else 64)
        draw.polygon([(x0, 30), (x1, 30), (x1 + 30 * right, 128), (x1, 226), (x0, 226), (x0 - 30 * left, 128)], fill=WHITE)
        turn = np.radians(np.arange(6) * 60)
        x, middle, wide = {"akigawa": (240, 636, 520), "nagatabashi": (220, 640, 590), "nagatabashi_back": (170, 560, 560)}[key]
        draw.polygon([(x + 90 * np.cos(v), 128 + 92 * np.sin(v)) for v in turn], fill=blue)
        fitted(image, narrow, number, x, 128, 104 if len(number) < 3 else 82, WHITE)
        for k, letter in enumerate(words):
            fitted(image, bold, letter, middle - wide / 2 + (k + 0.5) * wide / len(words), 92, 112, blue)
        fitted(image, narrow, roman, middle, 190, 76, blue, wide)
        out[f"guide_{key}"] = image
    out["route_fussa"] = ahead(bold, narrow)
    hazard = Image.new("RGB", (64, 512), (232, 182, 26))
    for y in range(-128, 640, 128):
        ImageDraw.Draw(hazard).polygon([(0, y + 64), (64, y), (64, y + 64), (0, y + 128)], fill=INK)
    out["hazard"] = hazard
    planks = Image.new("RGB", (1024, 64), WHITE)
    for x in range(0, 1024, 128):
        ImageDraw.Draw(planks).polygon([(x, 64), (x + 40, 0), (x + 84, 0), (x + 44, 64)], fill=(178, 196, 40))
    out["guard_planks"] = planks
    out["limit40"], draw = disc()
    draw.text((256, 250), "40", font=ImageFont.truetype(str(font), 270), fill=BLUE, anchor="mm")
    out["within"] = Image.new("RGB", (512, 128), WHITE)
    ImageDraw.Draw(out["within"]).polygon([(24, 64), (96, 14), (96, 46), (416, 46), (416, 14), (488, 64), (416, 114), (416, 82), (96, 82), (96, 114)], fill=RED)
    halt = Image.new("RGB", (512, 512), WHITE)
    ImageDraw.Draw(halt).polygon([(40, 18), (472, 18), (256, 462)], fill=RED)
    write(halt, font, "止まれ", 256, 120, 108, WHITE, upright=False)
    out["halt"] = halt
    out["crosswalk"] = Image.new("RGB", (512, 512), WHITE)
    draw = ImageDraw.Draw(out["crosswalk"])
    draw.polygon([(256, 16), (496, 214), (496, 496), (16, 496), (16, 214)], fill=(24, 80, 170))
    draw.polygon([(256, 84), (462, 452), (50, 452)], fill=WHITE)
    draw.ellipse([238, 160, 278, 200], fill=INK)
    draw.line([(258, 200), (250, 300)], fill=INK, width=44)
    for a, b in (((250, 296), (206, 396)), ((252, 296), (304, 390)), ((250, 216), (204, 280)), ((262, 216), (306, 270))):
        draw.line([a, b], fill=INK, width=22)
    for x in (108, 180, 252, 324, 396):
        draw.polygon([(x, 414), (x + 34, 414), (x + 26, 442), (x - 12, 442)], fill=INK)
    out["noentry"] = Image.new("RGB", (512, 512), WHITE)
    draw = ImageDraw.Draw(out["noentry"])
    draw.ellipse([10, 10, 502, 502], fill=(196, 28, 34))
    draw.rectangle([84, 212, 428, 300], fill=WHITE)
    lights = plate(bold, (128, 512), WHITE, [("前照灯点灯運動", 64, 90, 56, (206, 40, 40)), ("早めの", 64, 50, 30, BLUE, flat)], None)
    out["poster_lights"] = lights
    out |= lumber.signs(bold, narrow)
    return out


def lettered(draw, x, y, long, high, ink, gap=0.09):
    wide = {"E": 0.62, "L": 0.58, "V": 0.84, "n": 0.76}
    word = "ELEVEn"
    unit = long / (sum(wide[k] for k in word) + gap * (len(word) - 1))
    bar, stem = high * 0.24, unit * 0.27
    for letter in word:
        end = x + wide[letter] * unit
        if letter in "EL":
            draw.rectangle([x, y, x + stem, y + high], fill=ink)
            draw.rectangle([x, y + high - bar, end, y + high], fill=ink)
        if letter == "E":
            draw.rectangle([x, y, end, y + bar], fill=ink)
            draw.rectangle([x, y + (high - bar) / 2, end - unit * 0.04, y + (high + bar) / 2], fill=ink)
        if letter == "V":
            mid = (x + end) / 2
            draw.polygon([(x, y), (x + stem * 1.08, y), (mid, y + high * 0.66), (end - stem * 1.08, y), (end, y), (mid + stem * 0.62, y + high), (mid - stem * 0.62, y + high)], fill=ink)
        if letter == "n":
            turn = (end - x) / 2
            draw.rectangle([x, y, x + stem, y + high], fill=ink)
            draw.pieslice([x, y, end, y + 2 * turn], 180, 360, fill=ink)
            draw.rectangle([x + stem, y + turn, end, y + high], fill=ink)
            draw.pieslice([x + stem, y + bar, end - stem, y + 2 * turn - bar], 180, 360, fill=WHITE)
            draw.rectangle([x + stem, y + turn, end - stem, y + high], fill=WHITE)
        x = end + gap * unit


def charging(bold, narrow):
    from .forecourt import vehicle

    sky, deep, out = (74, 164, 214), (36, 104, 170), {}
    sign = Image.new("RGB", (512, 768), sky)
    pen = ImageDraw.Draw(sign)
    pen.rounded_rectangle([14, 14, 497, 753], 34, outline=WHITE, width=9)
    fitted(sign, narrow, "EV QUICK", 256, 110, 96, WHITE, 420)
    vehicle(pen, 256, 430, 2.1, WHITE)
    pen.rounded_rectangle([50, 580, 462, 690], 18, outline=WHITE, width=6)
    fitted(sign, narrow, "CHARGING POINT", 256, 635, 60, WHITE, 370)
    out["shop_ev"] = sign.resize((512, 1024), Image.LANCZOS)
    face = Image.new("RGB", (512, 1024), (224, 226, 226))
    pen = ImageDraw.Draw(face)
    pen.rectangle([110, 90, 420, 300], fill=(22, 24, 28))
    fitted(face, narrow, "急速充電器", 265, 160, 50, WHITE, 250)
    fitted(face, narrow, "EV / PHV", 265, 235, 40, WHITE, 180)
    pen.rectangle([110, 306, 420, 500], fill=(44, 132, 200))
    pen.rounded_rectangle([170, 336, 360, 470], 10, fill=(190, 204, 206), outline=(40, 44, 48), width=8)
    pen.rectangle([186, 352, 344, 420], fill=(96, 122, 118))
    pen.rectangle([110, 506, 420, 640], fill=(196, 222, 236))
    for k, word in enumerate(("1 プラグをつなぐ", "2 カードをかざす", "3 スタートを押す")):
        fitted(face, bold, word, 265, 532 + k * 40, 28, (30, 60, 100), 270)
    pen.ellipse([36, 150, 74, 188], fill=(200, 40, 36))
    pen.rectangle([20, 700, 491, 704], fill=(170, 174, 176))
    pen.rectangle([440, 740, 456, 830], fill=(60, 62, 66))
    for y in range(880, 980, 18):
        pen.rectangle([90, y, 420, y + 7], fill=(120, 124, 126))
    out["shop_charger"] = face
    slim = Image.new("RGB", (256, 512), (228, 232, 234))
    pen = ImageDraw.Draw(slim)
    pen.rounded_rectangle([16, 16, 239, 495], 30, outline=(120, 160, 190), width=8)
    pen.rounded_rectangle([44, 60, 211, 300], 16, fill=(50, 128, 190))
    pen.rectangle([70, 90, 185, 170], fill=(200, 214, 214))
    fitted(slim, bold, "受付", 128, 235, 56, WHITE, 120)
    fitted(slim, bold, "ここにタッチ", 128, 400, 36, deep, 180)
    out["shop_slim"] = slim
    floor = Image.new("RGB", (1024, 512), WHITE)
    pen = ImageDraw.Draw(floor)
    pen.rectangle([14, 14, 1009, 497], fill=(104, 160, 196))
    vehicle(pen, 330, 330, 2.6, WHITE)
    fitted(floor, bold, "EV", 760, 170, 190, WHITE, 300)
    fitted(floor, bold, "充電スペース", 760, 370, 96, WHITE, 420)
    rng = np.random.default_rng(4)
    worn = np.asarray(Image.fromarray((rng.random((64, 128)) * 255).astype(np.uint8)).resize((1024, 512), Image.BICUBIC), float) / 255
    fine = rng.random((512, 1024))
    share = np.clip((worn * 0.7 + fine * 0.5 - 0.62) * 4, 0, 0.8)[..., None]
    out["shop_evfloor"] = Image.fromarray((np.asarray(floor, float) * (1 - share) + np.array([92, 92, 90]) * share).astype(np.uint8))
    return out


def store_mark(size=512, framed=True):
    green, warm, hot = (0, 118, 80), (236, 122, 40), (206, 42, 40)
    big = 2 * size
    image = Image.new("RGB", (big, big), WHITE)
    draw = ImageDraw.Draw(image)
    if framed:
        draw.rounded_rectangle([12, 12, big - 13, big - 13], 90, fill=WHITE, outline=green, width=34)
    figure = Image.new("L", (big, big))
    pen = ImageDraw.Draw(figure)
    pen.ellipse([256, 76, 768, 520], fill=255)
    pen.ellipse([204, 410, 820, 950], fill=255)
    pen.ellipse([412, 196, 612, 390], fill=0)
    pen.ellipse([384, 560, 640, 800], fill=0)
    ink = Image.new("RGB", (big, big), hot)
    ImageDraw.Draw(ink).rectangle([0, 0, big, 440], fill=warm)
    image.paste(ink, (0, 0), figure)
    draw.rectangle([64, 398, big - 64, 622], fill=WHITE)
    lettered(draw, 92, 420, 840, 180, green)
    return image.resize((size, size), Image.LANCZOS)


def evened(image):
    size = tuple(2 ** round(np.log2(side)) for side in image.size)
    return image if size == image.size else image.resize(size, Image.LANCZOS)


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
    lime = (22, 112, 74)
    mark = store_mark()
    face = Image.new("RGB", (1536, 1024), WHITE)
    face.paste(store_mark(512, framed=False).resize((960, 960), Image.LANCZOS), (288, 31))
    out["shop_plate"] = face.resize((512, 512), Image.LANCZOS)
    pop, black, bold = (kin(font, style) for style in ("pop", "black", "bold"))
    pill = Image.new("RGB", (512, 256), WHITE)
    draw = ImageDraw.Draw(pill)
    draw.rectangle([0, 0, 280, 256], fill=(214, 40, 48))
    draw.rectangle([280, 0, 512, 256], fill=(30, 150, 90))
    draw.rounded_rectangle([16, 16, 496, 240], 108, fill=WHITE)
    fitted(pill, pop, "たばこ", 175, 108, 104, (206, 36, 46), 250)
    fitted(pill, black, "酒", 396, 108, 124, lime)
    fitted(pill, kin(font, "narrow"), "cigarette", 175, 198, 40, (206, 36, 46))
    fitted(pill, kin(font, "narrow"), "liquor", 396, 198, 40, lime)
    out["shop_pill"] = pill
    out |= fittings.pictures(write, font, black)
    pale, plain = (226, 228, 228), store_mark(framed=False)
    tall = Image.new("RGB", (604, 1000), pale)
    draw = ImageDraw.Draw(tall)
    draw.rectangle([8, 0, 595, 716], fill=WHITE)
    tall.paste(plain.resize((560, 640), Image.LANCZOS), (22, 24))
    for box in ((8, 0, 24, 716), (579, 0, 595, 716), (8, 700, 595, 716)):
        draw.rectangle(box, fill=lime)
    for x0, x1, ground, word in ((8, 196, (196, 24, 44), "ATM"), (207, 388, lime, "酒"), (399, 595, (196, 24, 44), "たばこ")):
        draw.rectangle([x0, 760, x1, 975], fill=ground)
        fitted(tall, pop, word, (x0 + x1) / 2, 868, 118, WHITE, x1 - x0 - 26)
    out["shop_tall"] = tall.resize((512, 1024), Image.LANCZOS)
    small = Image.new("RGB", (512, 512), WHITE)
    small.paste(plain.resize((470, 470), Image.LANCZOS), (21, 14))
    for box in ((0, 0, 13, 511), (498, 0, 511, 511), (0, 498, 511, 511)):
        ImageDraw.Draw(small).rectangle(box, fill=lime)
    out["shop_small"] = small
    feast = Image.new("RGB", (2048, 256))
    glow = np.linspace(0, 1, 2048)[None, :, None]
    feast = Image.fromarray(np.broadcast_to((1 - glow) * (206, 84, 26) + glow * (240, 170, 60), (256, 2048, 3)).astype(np.uint8))
    fitted(feast, black, "旨み広がる！", 250, 78, 74, WHITE, 400, [(8, (70, 30, 16))])
    fitted(feast, black, "スパイスの祭典", 250, 178, 74, WHITE, 420, [(8, (70, 30, 16))])
    fitted(feast, pop, "峠のカレーフェア", 1010, 126, 170, WHITE, 1020, [(20, (250, 214, 70)), (13, (176, 26, 28))], 0.08)
    pen = ImageDraw.Draw(feast)
    pen.ellipse([1640, 40, 1980, 230], fill=(244, 240, 230))
    pen.ellipse([1670, 56, 1950, 176], fill=(140, 74, 26))
    out["shop_name"] = feast.resize((1024, 128), Image.LANCZOS)
    quiet = plate(font, (512, 256), WHITE, [])
    ImageDraw.Draw(quiet).rectangle([0, 0, 512, 66], fill=lime)
    for word in (("お客様へのお願い", 256, 34, 44, WHITE), ("P", 84, 158, 150, BLUE), ("お静かに願います", 330, 156, 54, BLUE)):
        write(quiet, bold, *word, upright=False, width=320)
    out["shop_quiet"] = quiet
    rear = plate(font, (512, 256), WHITE, [])
    ImageDraw.Draw(rear).rectangle([0, 234, 512, 256], fill=lime)
    for word in (("お客様へのお願い", 256, 36, 46, lime), ("アイドリングはご遠慮願います", 256, 98, 27, (30, 32, 34)), ("長時間の駐車・飲食等お断り", 256, 147, 29, (30, 32, 34)), ("ごみは店内のごみ箱へ", 256, 198, 27, (196, 24, 44))):
        write(rear, bold, *word, upright=False, width=470)
    out["shop_rear"] = rear
    stand = Image.new("RGB", (512, 1024), WHITE)
    pen = ImageDraw.Draw(stand)
    pen.rectangle([0, 0, 511, 500], fill=lime)
    pen.polygon([(60, 210), (230, 70), (230, 150), (450, 150), (450, 270), (230, 270), (230, 350)], fill=WHITE)
    fitted(stand, pop, STORE, 256, 430, 84, WHITE, 440, slant=0.18)
    stand.paste(mark.resize((400, 400), Image.LANCZOS), (56, 560))
    out["shop_stand"] = stand
    out |= charging(bold, kin(font, "narrow"))
    out["shop_in"] = plate(bold, (256, 512), WHITE, [("駐車場", 128, 70, 70, lime, {**flat, "width": 220}), ("出入口", 128, 160, 70, lime, {**flat, "width": 220}), ("歩行者に", 128, 300, 48, INK, flat), ("ご注意ください", 128, 370, 48, INK, {**flat, "width": 220})], lime)
    out["shop_flag"] = plate(pop, (256, 1024), (196, 34, 40), [("お弁当フェア", 128, 70, 130, (250, 226, 120))], (250, 226, 120))
    out |= adverts(font) | streets(font)
    amber, red = (255, 150, 24), (255, 58, 34)
    out["led_bends"] = lamps(kin(font, "round"), [("カーブ多し", amber), ("走行注意", red)])
    out["led_deer"] = lamps(kin(font, "round"), [("動物飛び出し", amber), ("注意", red)])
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
    out |= corners.boards(plate, black, kin(font, "brush"))
    out |= crossroads.boards(entrance(font), fitted, black) | station.signs(fitted, bold, black, kin(font, "narrow")) | premises.boards(fitted, bold, black, kin(font, "narrow"), kin(font, "brush")) | premium.boards(fitted, bold, black, kin(font, "narrow")) | wayside_d.boards(fitted, bold, black, kin(font, "narrow")) | wayside_e.boards(fitted, bold, black) | wayside_f.boards(fitted, bold, black, kin(font, "brush")) | wayside_g.boards(fitted, bold, black, kin(font, "brush"), HALL)
    return {name: evened(image) for name, image in out.items()}
