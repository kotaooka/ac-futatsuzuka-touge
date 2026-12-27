import numpy as np
from PIL import Image

from . import roadside, traffic, wayside_e
from .grid import ORIGIN
from .mesh import to_track

ROADS = ("road_-?", "lane", "yard_concrete")
LINES = ("navi", "white", "yellow", "road_red", "road_worn", "road_green", "road_pale", "manhole")
GRASS = ("ground_?", "land_?")
STONE = ("gravel", "plant_rust", "gutter_?", "rib_concrete", "face_?", "wall_concrete", "wall_aged", "wall_rib", "wall_post", "wall_brick", "wall_brown", "wall_tile", "wall_shop", "brick_walk", "walk_plain", "walk_brick", "walk_tar", "walk_grey", "paver_?", "grate", "bed_block", "wall_block", "wall_plank", "wall_split", "wall_slat", "wall_brickface", "shutter_box", "wall_umber", "wall_greige", "wall_light", "wall_cream", "wall_timber", "wall_mortar", "porch_?", "walk_mouth", "eave_board", "kerb_stone", "kerb_walk", "kerb_orange", "kerb_plain", "planting", "trim_?", "recess", "roof_flat", "roof_concrete", "grave", "pole", "gas_slab", "gas_wall_?", "crag", "log_end", "slat_brown", "pole_cream", "wall_plank_old", "wall_siding", "wall_window", "wall_works", "stone_old", "wall_char", "wall_civic", "wall_mortar_old", "tile_edge", "timber_old", "wayd_timber", "wayg_timber", "yard_crush", "yard_sand", "yard_soil")
SMOOTH = ("store_?", "vend_?", "rail", "shop_?", "gas_band_?", "gas_red", "gas_yellow", "gas_floor", "gas_post", "gas_room_?", "pipe_green", "pipe_forest", "pipe_sage", "pipe_teal", "pipe_navy", "pipe_sky", "pipe_mint", "pipe_white", "window_pane", "sash_dark", "grille", "steel", "beam_white", "bolt", "panel_hole", "locker", "locker_plain", "wall_metal", "case_white", "bottle", "band_orange", "sill_rust", "orange", "mirror", "sign_?", "signal", "signal_*", "bracket", "sash_brown", "fence", "fence_parts", "gas_brush", "gas_ceiling", "gas_garage", "gas_light", "gas_tank", "gas_tyre", "panel_white", "roof_brown", "wall_aqua", "wall_ochre", "wall_zinc", "panel", "sheet", "cone", "bar", "barricade", "barricade_leg", "lamp_glow", "lamp_side", "lamp_body", "lamp_cone", "window_glow", "prefab", "prefab_window", "prefab_door", "paint_blue", "roof_red", "roof_grey", "roof_slate", "roof_kawara", "roof_kawara_red", "roof_kawara_brown", "roof_white", "roof_tin_?", "ridge_cap", "sash_white", "door_house", "wall_navy", "pole_parts", "awning_white", "board_dark", "fascia_white", "flasher_?", "gate_blue", "marker_amber", "rust_iron", "shutter_grey", "umber_band", "water", "wayd_crossing", "wayd_dark", "wayd_rib", "wayd_shutter", "wayd_yellow", "wayg_black", "wayg_box", "wayg_eave", "wayg_glass", "wayg_olive", "wayg_teal", "wayg_yellow", "yard_machine", "torii_red")
ROUGH = (*GRASS, "car_cover", "car_cover_silver", "canopy", "meadow", "conifer", "leafy", "far_conifer", "far_leafy", "far_stand", "spray", "spray_azalea", "spray_fresh", "spray_bamboo", "spray_gold", "spray_dark", "shrub", "creeper", "tuft", "hedge", "azalea", "bark_?", "net", "net_white", "net_birds", "net_black", "flag", "culm", "culm_dry", "cloth_red", "yard_bag", "yard_tarp")
SOAKED = (*ROADS, *STONE, "soil")
COVERED = (*ROADS, *LINES, *STONE, "soil", "hedge", "azalea", "wall_?", "window_pane", "sash_dark", "grille", "prefab")
MIST = 8

LIGHTS = """[INCLUDE]
INCLUDE=common/conditions.ini, common/materials_track.ini

[LIGHT_SERIES_0]
ACTIVE=1
DESCRIPTION=street lamps
MATERIALS=lamp_glow
DIRECTION=0,-1,0
SPOT=172
SPOT_SHARPNESS=0
RANGE=80
RANGE_GRADIENT_OFFSET=0
FADE_AT=850
FADE_SMOOTH=30
CLUSTER_THRESHOLD=5
COLOR=236,234,228,0.03
SINGLE_FREQUENCY=0
CONDITION=NIGHT_SMOOTH

[LIGHT_SERIES_5]
ACTIVE=1
DESCRIPTION=light from the windows of the houses
MATERIALS=window_glow
DIRECTION=NORMAL
SPOT=160
SPOT_SHARPNESS=0.1
RANGE=11
RANGE_GRADIENT_OFFSET=0.1
FADE_AT=130
FADE_SMOOTH=40
CLUSTER_THRESHOLD=2.5
COLOR=255,186,120,0.014
SINGLE_FREQUENCY=0
CONDITION=NIGHT_SMOOTH

[MATERIAL_ADJUSTMENT_0]
ACTIVE=1
DESCRIPTION=street lamp lenses
MATERIALS=lamp_glow
KEY_0=ksEmissive
VALUE_0=225,235,255,0.3
VALUE_0_OFF=0,0,0
CONDITION=NIGHT_SMOOTH

[MATERIAL_ADJUSTMENT_9]
ACTIVE=1
DESCRIPTION=the sides of the street lamp covers
MATERIALS=lamp_side
KEY_0=ksEmissive
VALUE_0=225,235,255,0.05
VALUE_0_OFF=0,0,0
CONDITION=NIGHT_SMOOTH

[MATERIAL_ADJUSTMENT_10]
ACTIVE=1
DESCRIPTION=the housings of the street lamps catching their own light
MATERIALS=lamp_body
KEY_0=ksEmissive
VALUE_0=225,235,255,0.004
VALUE_0_OFF=0,0,0
CONDITION=NIGHT_SMOOTH

[CONDITION_0]
NAME=FUTATSUZUKA_CONES
INPUT=SUN
LUT=(|0=0|86=0|88=1|180=1|)
FLASHING_FREQUENCY=1
FLASHING_SMOOTHNESS=0.3
FLASHING_SKIP_OFF_STATE=0
FLASHING_NOISE_AMPLITUDE=0
FLASHING_MIN_VALUE=0.0
FLASHING_SYNCED=1

[LIGHT_SERIES_1]
ACTIVE=1
DESCRIPTION=warning lamps on the cones
MATERIALS=lamp_cone
DIRECTION=0,1,0
SPOT=360
RANGE=4
RANGE_GRADIENT_OFFSET=0.2
FADE_AT=250
FADE_SMOOTH=30
CLUSTER_THRESHOLD=0.5
COLOR=255,60,20,0.004
CONDITION=FUTATSUZUKA_CONES

[MATERIAL_ADJUSTMENT_1]
ACTIVE=1
DESCRIPTION=warning lamp lenses
MATERIALS=lamp_cone
KEY_0=ksEmissive
VALUE_0=255,60,20,0.12
VALUE_0_OFF=0,0,0
CONDITION=FUTATSUZUKA_CONES

[MATERIAL_ADJUSTMENT_2]
ACTIVE=1
DESCRIPTION=lit windows at night
MATERIALS=window_glow
KEY_0=ksEmissive
VALUE_0=255,170,100,0.008
VALUE_0_OFF=0,0,0
CONDITION=NIGHT_SMOOTH

[MATERIAL_ADJUSTMENT_6]
ACTIVE=1
DESCRIPTION=the lit signs of the fuel stations and the drugstore
MATERIALS=gas_light, gas_band_amber, sign_gas_brand, sign_gas_price_amber, sign_gas_price_farm, sign_gas_room, sign_gas_blue, sign_gas_farm, sign_drug_name, sign_drug_mark, sign_bank_mark, sign_bank_atm, vend_front, wayd_crossing
KEY_0=ksEmissive
VALUE_0=255,248,232,0.008
VALUE_0_OFF=0,0,0
CONDITION=NIGHT_SMOOTH

[MATERIAL_ADJUSTMENT_7]
ACTIVE=1
DESCRIPTION=the inside of the shop by day
MATERIALS=shop_light, shop_shelf, shop_room, shop_drink, shop_frozen, shop_mags, shop_tobacco, shop_menu, shop_hot, shop_till, gas_light, gas_floor, gas_room_amber, gas_room_farm, sign_gas_goods, sign_gas_pump_amber, sign_gas_pump_farm
KEY_0=ksEmissive
VALUE_0=255,250,240,0.006
VALUE_0_OFF=0,0,0
CONDITION=FUTATSUZUKA_DAY

[CONDITION_3]
NAME=FUTATSUZUKA_DAY
INPUT=SUN
LUT=(|0=1|86=1|88=0|180=0|)

[CONDITION_4]
NAME=FUTATSUZUKA_SIGNALS
INPUT=SUN
LUT=(|0=0|86=0|88=1|180=1|)
FLASHING_FREQUENCY=1.3
FLASHING_SMOOTHNESS=0.15
FLASHING_SKIP_OFF_STATE=0
FLASHING_NOISE_AMPLITUDE=0
FLASHING_MIN_VALUE=0.0
FLASHING_SYNCED=1

[MATERIAL_ADJUSTMENT_3]
ACTIVE=1
DESCRIPTION=the road information board by day
MATERIALS=sign_led_bends, sign_led_deer
KEY_0=ksAmbient
VALUE_0=1.1
VALUE_0_OFF=0.3
CONDITION=FUTATSUZUKA_DAY

[MATERIAL_ADJUSTMENT_4]
ACTIVE=1
DESCRIPTION=signals flashing at night
MATERIALS=signal_t_m_yellow
KEY_0=ksEmissive
VALUE_0=255,150,20,0.02
VALUE_0_OFF=0,0,0
CONDITION=FUTATSUZUKA_SIGNALS

[MATERIAL_ADJUSTMENT_5]
ACTIVE=1
DESCRIPTION=red signals flashing at night
MATERIALS=signal_t_s_red
KEY_0=ksEmissive
VALUE_0=255,34,22,0.012
VALUE_0_OFF=0,0,0
CONDITION=FUTATSUZUKA_SIGNALS

[MATERIAL_ADJUSTMENT_8]
ACTIVE=1
DESCRIPTION=the inside of the lit fuel stations
MATERIALS=store_shelves, gas_ceiling, gas_band_farm, gas_room_amber, gas_room_farm, sign_gas_pump_amber, sign_gas_pump_farm, sign_gas_goods, gas_floor, gas_red
KEY_0=ksEmissive
VALUE_0=255,244,224,0.004
VALUE_0_OFF=0,0,0
CONDITION=NIGHT_SMOOTH

[MATERIAL_ADJUSTMENT_11]
ACTIVE=1
DESCRIPTION=daylight thrown up from the concrete to the canopy of the fuel stations
MATERIALS=gas_ceiling
KEY_0=ksEmissive
VALUE_0=255,250,240,0.017
VALUE_0_OFF=0,0,0
CONDITION=FUTATSUZUKA_DAY

[MATERIAL_ADJUSTMENT_12]
ACTIVE=1
DESCRIPTION=the lit signs of the shop
MATERIALS=shop_band, sign_shop_name, sign_shop_plate, sign_shop_tall, sign_shop_small
KEY_0=ksEmissive
VALUE_0=255,248,232,0.0085
VALUE_0_OFF=0,0,0
CONDITION=NIGHT_SMOOTH

[MATERIAL_ADJUSTMENT_13]
ACTIVE=1
DESCRIPTION=the inside of the lit shop
MATERIALS=shop_light, shop_room, shop_shelf, shop_drink, shop_frozen, shop_mags, shop_tobacco, shop_menu, shop_hot, shop_till, shop_cafe, shop_wood, shop_blind, shop_floor, shop_eaves, shop_trim, sign_shop_flag, sign_shop_pill, sign_shop_bins, sign_shop_atm, sign_shop_copier, shop_step
KEY_0=ksEmissive
VALUE_0=255,244,224,0.0015
VALUE_0_OFF=0,0,0
CONDITION=NIGHT_SMOOTH

[MATERIAL_ADJUSTMENT_14]
ACTIVE=1
DESCRIPTION=the road information board
MATERIALS=sign_led_bends, sign_led_deer
KEY_0=ksEmissive
VALUE_0=255,255,255,0.012
VALUE_0_OFF=0,0,0
CONDITION=NIGHT_SMOOTH

[LIGHT_SERIES_4]
ACTIVE=1
DESCRIPTION=glow of the vending machine
MATERIALS=vend_front
DIRECTION=NORMAL
SPOT=150
SPOT_SHARPNESS=0.2
RANGE=6
RANGE_GRADIENT_OFFSET=0.2
FADE_AT=150
FADE_SMOOTH=30
CLUSTER_THRESHOLD=1
COLOR=240,246,255,0.012
SINGLE_FREQUENCY=0
CONDITION=NIGHT_SMOOTH
"""

WEATHER = """[CONDITION_1]
NAME=FUTATSUZUKA_MIST_TIME
INPUT=SUN
LUT=(|0=0.2|70=0.3|84=1|96=1|110=0.6|180=0.6|)
LAG=0.97

[CONDITION_2]
NAME=FUTATSUZUKA_MIST_WET
INPUT=RAIN_WETNESS
LUT=(|0=0|1=1|)
LAG=0.97
"""


def names(group):
    return ", ".join(group)


def numbers(values):
    return ", ".join(f"{v:.2f}" for v in np.ravel(values))


WATER = """[Material_Water]
Materials = water
Type = POND
UseRecommendedTextures = 1
UnevenWaterFix = 1
"""


def rain():
    return "\n".join(("[RAIN_FX]", f"PUDDLES_MATERIALS = {names(ROADS)}", f"SOAKING_MATERIALS = {names(SOAKED)}", f"SMOOTH_MATERIALS = {names(SMOOTH)}", f"ROUGH_MATERIALS = {names(ROUGH)}", f"LINES_MATERIALS = {names(LINES)}")) + "\n"


def grass():
    return "\n".join((
        "[GRASS_FX]", f"GRASS_MATERIALS = {names(GRASS)}", f"OCCLUDING_MATERIALS = {names(COVERED)}", "ORIGINAL_GRASS_MATERIALS =", "MASK_BLUR = 1",
        "SHAPE_SIZE = 1.8", "SHAPE_TIDY = 0", "SHAPE_CUT = 0", "SHAPE_WIDTH = 1")) + "\n"


def mists(road, floor, origin=ORIGIN, count=MIST, reach=12.0, lift=1.2):
    s = np.linspace(road.s[-1] * 0.08, road.s[-1] * 0.95, count)
    sides = []
    for side in ("left", "right"):
        at, _, z = roadside.beside(road, side, s, np.full(count, reach))
        sides.append(to_track(np.c_[at, roadside.level(floor, at, z)], origin))
    sides = np.stack(sides)
    low = sides[np.argmin(sides[..., 1], axis=0), np.arange(count)]
    return low + [0.0, lift, 0.0]


def smoke(spots):
    return "\n".join(f"""[SMOKE_{i}]
POSITION = {numbers(p)}
DIRECTION = 0, 1, 0
SPEED = 0.05
SIZE = 7
COLOR = 0.78, 0.82, 0.86, 0.22
COLOR_CONSISTENCY = 0.9
SPREAD = 1
GROW = 0.4
INTENSITY = 0.12 * FUTATSUZUKA_MIST_TIME + 0.25 * FUTATSUZUKA_MIST_WET
THICKNESS = 0.3
LIFE = 30
TARGET_Y_VELOCITY = 0.02
""" for i, p in enumerate(spots))


def lamps(places):
    return "\n".join(f"""[LIGHT_{i}]
ACTIVE=1
DESCRIPTION=light from the shop
POSITION={numbers(p)}
DIRECTION={numbers(way)}
SPOT={spot}
SPOT_SHARPNESS=0.2
RANGE={reach}
RANGE_GRADIENT_OFFSET=0.3
FADE_AT=220
FADE_SMOOTH=40
COLOR=255,244,224,{power}
SINGLE_FREQUENCY=0
CONDITION=NIGHT_SMOOTH
""" for i, (p, way, spot, reach, power) in enumerate(places))


def config(spots=(), places=()):
    return "\n".join(("[ABOUT]\nAUTHOR=kotaooka\n", LIGHTS, traffic.config(), wayside_e.config(), lamps(places), rain(), grass(), WATER, WEATHER, smoke(spots)))


def pictures():
    cone = np.empty((256, 16, 3), np.uint8)
    cone[:] = (206, 44, 24)
    for low, high in ((60, 100), (130, 175)):
        cone[low:high] = (226, 226, 220)
    cone[240:] = (34, 34, 34)
    bar = np.empty((64, 16, 3), np.uint8)
    bar[:32], bar[32:] = (222, 178, 24), (28, 28, 28)
    stripes = np.empty((64, 256, 3), np.uint8)
    y, x = np.mgrid[:64, :256]
    stripes[:] = (232, 112, 132)
    stripes[((x + y) // 32) % 2 == 0] = (236, 214, 96)
    stripes[:6], stripes[-6:] = (232, 112, 132), (232, 112, 132)
    out = {"cone": Image.fromarray(cone), "bar": Image.fromarray(bar), "lamp_cone": Image.new("RGB", (16, 16), (190, 40, 24))}
    return out | {"barricade": Image.fromarray(stripes), "barricade_leg": Image.new("RGB", (16, 16), (226, 104, 128))}
