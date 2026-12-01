from controller import Supervisor, Keyboard
from ultralytics import YOLO
import numpy as np
import cv2
import math
import os
import traceback


def load_env_file():
    # Busca un .env subiendo desde este archivo (raiz del repo) y carga sus
    # variables sin sobrescribir las que ya existan en el entorno.
    directory = os.path.dirname(os.path.abspath(__file__))
    while True:
        path = os.path.join(directory, ".env")
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as env_file:
                for line in env_file:
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    name, value = line.split("=", 1)
                    name = name.strip()
                    if name.startswith("export "):
                        name = name[len("export "):].strip()
                    value = value.strip().strip('"').strip("'")
                    if name and value and name not in os.environ:
                        os.environ[name] = value
            return path
        parent = os.path.dirname(directory)
        if parent == directory:
            return None
        directory = parent


load_env_file()

from puente import PuenteComandos  # noqa: E402  (mismo directorio del controlador)
from lidar import distancias_por_sector  # noqa: E402
import lidar  # noqa: E402
import profundidad  # noqa: E402
import mapa as mapa_mod  # noqa: E402
import planificador  # noqa: E402
import personas  # noqa: E402
import avisos  # noqa: E402
import camara_agente  # noqa: E402
import base64  # noqa: E402

# ===================================================
# CONFIGURACION - AJUSTAR EN TU ESCENARIO
# ===================================================
WHEEL_RADIUS = 0.0625
DISTANCE_TO_CENTER = 0.2226
SPEED_MAX = 0.95
SPEED_MIN = -0.30
ANGULAR_SPEED_MAX = 0.30
SPEED_INCREMENT = 0.05
ANGULAR_SPEED_INCREMENT = 0.05

WORLD_UP_AXIS = "Z"                 # Tu mundo parece usar Z como vertical.
ROBOT_FORWARD_AXIS = "+X"          # Verificar que +X sea el frente real del MiR100.
TURN_SIGN = 1.0                    # Cambiar a -1.0 SOLO si el robot gira al reves.
LIDAR_SWAP_SIDES = False           # Cambiar a True SOLO si izq/der del LiDAR estan invertidas.

DESTINATIONS = {ord("1"): "ENTREGA_1", ord("2"): "ENTREGA_2", ord("3"): "ENTREGA_3"}
ARRIVAL_DISTANCE = 0.30
NAVIGATION_SPEED = 0.23
NAVIGATION_TURN_SPEED = 0.25
NAVIGATION_ANGLE_TOLERANCE = 0.12

# Distancias en metros. Deben validarse segun el ancho real del robot y su entorno.
SAFE_DISTANCE_FRONT = 1.00
SAFE_DISTANCE_BACK = 0.80
FRONT_CLEAR_DISTANCE = 1.35
SIDE_MIN_DISTANCE = 0.65
SIDE_DESIRED_DISTANCE = 0.90
SIDE_KP = 0.32
AVOID_FORWARD_SPEED = 0.13
AVOID_TURN_SPEED = 0.25
AVOID_MIN_TRAVEL = 1.00            # Distancia minima recorrida antes de volver a apuntar al destino.
AVOID_MAX_SECONDS = 25.0          # No insistir indefinidamente ante una ruta bloqueada.
AVOID_HEADING_TOLERANCE = 0.30
MAX_AVOID_ATTEMPTS = 8

YOLO_MODEL = "yolo11n.pt"
YOLO_CONFIDENCE = 0.55
# Personas: detector dedicado (construir_detector_personas.py). Medido sobre 39 imagenes del
# peaton de Webots (frente, perfil y espalda, 1.3-3.8 m): YOLO11n 4/39, YOLO-World 14/39,
# YOLO26s 17/39, YOLOE-26s "person" 23/39 con umbral 0.15. De cerca la camara solo ve piernas
# y ninguno detecta bien: eso lo cubre la memoria de personas (remembered_people).
# Se usa el primero que exista; si no hay ninguno, YOLO11n con umbral bajo.
DETECTORES_PERSONAS = (("yoloe_personas.pt", 0.15), ("yolo_personas.pt", 0.25))
YOLO_CONFIANZA_PERSONA_YOLO11 = 0.35
PERSONA_PROPORCION_MIN = 1.3
YOLO_EVERY_N_STEPS = 3
PERSON_CLEAR_DETECTIONS = 5       # 5 inferencias seguidas sin persona bloqueando antes de reanudar.
# PRIORIDAD, regla de seguridad (personas.VigilanciaPersonas / EscaneoPersonas):
# 1. Una persona DELANTE o A LOS LADOS a menos de PERSONA_PARADA_M detiene al robot AL INSTANTE,
#    sin esperar orden, y se avisa por que (evento persona_cerca).
# 2. Para seguir: nadie a menos de PERSONA_LIBRE_M (en cualquier direccion) durante PERSONA_LIBRE_S,
#    y despues un escaneo de 180 grados (mirar a +45 y -45 y volver) sin nadie a menos de
#    PERSONA_LIBRE_M. Si en el escaneo aparece alguien, vuelve a esperar y repite.
PERSONA_PARADA_M = 2.0            # m de holgura (desde el borde del robot) que provocan la parada
PERSONA_ANGULO_VIGILANCIA = 120.0 # grados a cada lado: delante y a los lados (detras no cuenta)
PERSONA_LIBRE_M = 3.0             # m: nadie mas cerca que esto para poder seguir
PERSONA_LIBRE_S = 2.0             # la zona libre sin nadie (camara y LiDAR) este tiempo = escanear
PERSONA_ESCANEO_GRADOS = (45.0, -45.0, 0.0)   # objetivos del escaneo respecto al rumbo de la parada
PERSONA_ESCANEO_OMEGA = 0.30      # rad/s del giro del escaneo (unos 13 s en total)
PERSONA_ESCANEO_BLOQUEO_S = 3.0   # la seguridad impide el giro del escaneo este tiempo = no se pudo escanear
PERSONA_ESPERA_S = 30.0           # segundos (de simulacion) de espera; despues la tarea termina "detenida" y
                                  # decide el agente (con fotos). Cada orden puede cambiarlo: espera_persona_s
ESPERA_PERSONA_MIN_S, ESPERA_PERSONA_MAX_S = 5.0, 300.0
CAMARA_JPEG_CALIDAD = 70          # fotos para el agente (ver_camara): ~40 KB, ~414 tokens a 640x480
PERSONA_RASTRO_M = 0.45           # ecos del LiDAR a menos de esto de donde estaba = sigue ahi (sus piernas)
PERSONA_RASTRO_MAX_S = 15.0       # el LiDAR solo mantiene a una persona hasta esto despues de la ultima vez que la
                                  # camara la vio: si no, una deteccion falsa junto a una caja duraria para siempre
# Ademas, la seguridad final nunca avanza hacia una persona DELANTE a menos de esto (tambien en manual).
PERSONA_PARADA_FRENTE_M = 1.50
VERSION_CONTROLADOR = "2026-11-30 personas: parada inmediata a 2 m; sigue solo sin nadie a 3 m tras escaneo de 180 grados"
PERSONA_REPETIR_AVISO_S = 20.0    # cada cuanto repite "por favor, muevase" mientras espera
FRASE_PEDIR_PASO = "Hola. Por favor, muévase del camino para que pueda continuar."
FRASE_REPETIR = "Por favor, muévase del camino."
FRASE_GRACIAS = "Gracias. Continúo."
FRASE_NO_PUEDO = "No puedo continuar. Espero instrucciones."
PERSONA_ANGULO_FRENTE = 35.0      # grados a cada lado que cuentan como "delante"
PERSONA_LENTO_M = 2.0             # mas cerca que esto: velocidad reducida
PERSONA_VELOCIDAD = 0.12          # m/s cerca de personas
PERSONA_ZONA_RADIO = 1.0          # m: zona que la ruta evita (el seguimiento recorta ~0.05-0.1 m en curvas)
PERSONA_MEMORIA_S = 3.0           # s que una zona de "rodear" sigue tras dejar de verse
PERSONA_RECUERDO_S = 10.0         # s que una persona cuenta para la PARADA aunque ya no este en camara
PERSONA_FUSION_M = 0.8            # detecciones a menos de esto son la misma persona
PERSONA_EXCLUSION_MAPA_M = 0.7    # m alrededor de cada persona recordada que no se marca ocupado en el mapa
# Opciones por orden (ir_a, ir_a_punto, girar, avanzar): ver parse_task_options.
OPCIONES_AL_VER_PERSONA = ("continuar", "rodear", "detenerse", "esperar")   # defecto: continuar
DISTANCIA_PERSONA_DEFECTO = 3.0   # m de holgura para "detenerse" / "esperar"
VELOCIDAD_MIN, VELOCIDAD_MAX_ORDEN = 0.05, 0.60
LOG_EVERY_STEPS = 30

# Camara de profundidad: obstaculos por encima del plano del LiDAR (mesas, cintas).
PROFUNDIDAD_ACTIVA = os.getenv("MIR_PROFUNDIDAD", "1") != "0"   # MIR_PROFUNDIDAD=0 la apaga (comparaciones A/B)
PROFUNDIDAD_CADA_N_PASOS = 2       # se procesa cada N pasos; la ultima lectura se reutiliza
OBSTACULO_ALTO_AVISO_SEGUNDOS = 10.0

SAFE_DISTANCE_SIDE = 0.60      # Margen inicial conservador; calibrar para el robot.
SAFE_DISTANCE_DIAGONAL = 0.95  # No atravesar esquinas de maquinaria.
TURN_CLEARANCE_MIN = 0.65      # Distancia lateral minima para permitir una rotacion.
LIDAR_UNKNOWN_IS_BLOCKED = True
LOG_SECTOR_INTERVAL = 30

# Puente de comandos (agente / MCP): TCP local, JSON por linea. Ver puente.py.
PUENTE_ACTIVO = True
PUENTE_PUERTO = int(os.getenv("MIR_PUENTE_PUERTO", "5555"))

# Vigilancia de tareas: convierte bloqueos silenciosos en fallos con motivo.
SIN_PROGRESO_SEGUNDOS = 20.0       # Navegando sin moverse SIN_PROGRESO_DISTANCIA en este tiempo = fallo.
BLOQUEO_NAVEGACION_SEGUNDOS = 5.0  # La seguridad frenando la navegacion este tiempo = fallo con la regla exacta.
PUNTO_MAX_COORDENADA = 50.0        # ir_a_punto: limite de cordura para x e y (m).
SIN_PROGRESO_DISTANCIA = 0.10
LIDAR_SIN_DATOS_SEGUNDOS = 10.0    # LiDAR sin lecturas suficientes durante una tarea = fallo.
PERSONA_BLOQUEANDO_SEGUNDOS = 15.0 # Aviso (no fallo) si una persona frena la tarea tanto tiempo.

# Maniobras cortas pedidas por el agente; la capa de seguridad sigue aplicando.
MANIOBRA_MAX_GRADOS = 180.0
MANIOBRA_MAX_METROS = 1.0
MANIOBRA_VELOCIDAD = 0.12
MANIOBRA_GIRO = 0.25
MANIOBRA_TIEMPO_MAX = 30.0
MANIOBRA_BLOQUEO_SEGUNDOS = 3.0    # Seguridad bloqueando la maniobra este tiempo = fallo.

# Mapa de ocupacion + ruta A* (planificador.py): ir_a / ir_a_punto planifican la ruta
# alrededor de lo conocido en vez de ir en linea recta y esquivar a ciegas.
PLANIFICADOR_ACTIVO = os.getenv("MIR_PLANIFICADOR", "1") != "0"   # MIR_PLANIFICADOR=0 vuelve a la navegacion reactiva
MAPA_CADA_N_PASOS = 3
PLAN_VELOCIDAD = 0.45
PLAN_OMEGA = 0.40
# Siguiendo una ruta planificada (que ya guarda distancia a lo conocido), la seguridad
# final usa margenes de choque, no de comodidad: si no, frena rutas validas en pasillos.
PLAN_FRENTE_MIN = 0.35
PLAN_DIAGONAL_MIN = 0.25
PLAN_LADO_MIN = 0.12
PLAN_GIRO_MIN = 0.25
PLAN_LLEGADA_CERCA = 0.60          # la meta cae en un obstaculo: llegar a esto cuenta como exito

# Memoria espacial: el mapa se guarda con la tecla G y se carga al arrancar, asi el A* empieza
# conociendo lo ya visto. Solo se guarda a pedido: un guardado automatico fijaria en el mapa
# obstaculos pasajeros (una persona caminando). MIR_MEMORIA_MAPA=0 arranca con el mapa vacio.
MEMORIA_MAPA_ACTIVA = os.getenv("MIR_MEMORIA_MAPA", "1") != "0"
MEMORIA_MAPA_ARCHIVO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "memoria_mapa.npz")

MODE_PLAN = "PLAN"
MODE_GOAL = "GOAL"
MODE_AVOID_TURN = "AVOID_TURN"
MODE_AVOID_FOLLOW = "AVOID_FOLLOW"
MODE_WAIT_PERSON = "WAIT_PERSON"

# ===================================================
# FUNCIONES
# ===================================================
def clamp(value, minimum, maximum):
    return max(minimum, min(maximum, value))


def axis_vector(axis):
    axes = {"+X": [1.0, 0.0, 0.0], "-X": [-1.0, 0.0, 0.0], "+Y": [0.0, 1.0, 0.0], "-Y": [0.0, -1.0, 0.0], "+Z": [0.0, 0.0, 1.0], "-Z": [0.0, 0.0, -1.0]}
    return np.array(axes[axis], dtype=float)


def planar_position(node):
    position = np.array(node.getPosition(), dtype=float)
    up = axis_vector("+" + WORLD_UP_AXIS)
    return position - np.dot(position, up) * up


def goal_geometry(robot_node, target):
    # target: punto en el plano del suelo (np.array de 3, como planar_position).
    displacement = target - planar_position(robot_node)
    distance = float(np.linalg.norm(displacement))
    if distance < 0.0001:
        return distance, 0.0
    up = axis_vector("+" + WORLD_UP_AXIS)
    orientation = np.array(robot_node.getOrientation(), dtype=float).reshape((3, 3))
    forward = orientation.dot(axis_vector(ROBOT_FORWARD_AXIS))
    forward -= np.dot(forward, up) * up
    forward_norm = float(np.linalg.norm(forward))
    if forward_norm < 0.0001:
        raise ValueError("ROBOT_FORWARD_AXIS apunta en vertical: revisa el eje delantero")
    forward /= forward_norm
    desired = displacement / distance
    angle_error = math.atan2(float(np.dot(up, np.cross(forward, desired))), float(np.dot(forward, desired)))
    return distance, angle_error


def read_lidar_distances(front_lidar, back_lidar):
    # Sectores por angulo real en el marco del robot (ver lidar.py); las distancias
    # son holgura al borde de la huella del robot. Una zona sin rayos validos
    # nunca se considera despejada: su sector vale 0.0 y ok=False.
    empty = {"left": 0.0, "front_left": 0.0, "front": 0.0, "front_right": 0.0, "right": 0.0, "back": 0.0, "ok": False}
    try:
        front_values = front_lidar.getLayerRangeImage(0)
        back_values = back_lidar.getLayerRangeImage(0)
        if not front_values or not back_values:
            return empty
        data = distancias_por_sector(front_values, back_values, front_lidar.getMaxRange(), back_lidar.getMaxRange(),
                                     math.degrees(front_lidar.getFov()))
    except Exception as error:
        print("ERROR LIDAR: {}".format(error))
        return empty

    if LIDAR_SWAP_SIDES:
        data["left"], data["right"] = data["right"], data["left"]
        data["front_left"], data["front_right"] = data["front_right"], data["front_left"]

    data["ok"] = all(data[k] > 0.0 for k in ("left", "front_left", "front", "front_right", "right", "back"))
    return data


def forward_corridor_clear(scan):
    return scan["ok"] and scan["front"] >= SAFE_DISTANCE_FRONT and scan["front_left"] >= SAFE_DISTANCE_DIAGONAL and scan["front_right"] >= SAFE_DISTANCE_DIAGONAL and scan["left"] >= SAFE_DISTANCE_SIDE and scan["right"] >= SAFE_DISTANCE_SIDE


def plan_forward_clear(scan):
    return scan["ok"] and scan["front"] >= PLAN_FRENTE_MIN and scan["front_left"] >= PLAN_DIAGONAL_MIN \
        and scan["front_right"] >= PLAN_DIAGONAL_MIN and scan["left"] >= PLAN_LADO_MIN and scan["right"] >= PLAN_LADO_MIN


def plan_turn_clear(scan, direction):
    if not scan["ok"]:
        return False
    if direction == "LEFT":
        return scan["left"] >= PLAN_GIRO_MIN and scan["front_left"] >= PLAN_GIRO_MIN
    return scan["right"] >= PLAN_GIRO_MIN and scan["front_right"] >= PLAN_GIRO_MIN


def turn_clearance(scan, direction):
    # Una medida del costado no garantiza que el robot pueda girar: exigir tambien diagonal.
    if not scan["ok"]:
        return False
    if direction == "LEFT":
        return scan["left"] >= TURN_CLEARANCE_MIN and scan["front_left"] >= TURN_CLEARANCE_MIN
    if direction == "RIGHT":
        return scan["right"] >= TURN_CLEARANCE_MIN and scan["front_right"] >= TURN_CLEARANCE_MIN
    return False


def scan_text(scan):
    return "I {:.2f} DI {:.2f} F {:.2f} DD {:.2f} D {:.2f}".format(scan["left"], scan["front_left"], scan["front"], scan["front_right"], scan["right"])


def choose_avoid_direction(scan):
    # Regla local: solo lados con espacio para girar (costado Y diagonal);
    # entre ellos, el que tenga mas espacio libre. None si ninguno sirve.
    candidates = []
    for direction, side, diagonal in (("LEFT", "left", "front_left"), ("RIGHT", "right", "front_right")):
        if turn_clearance(scan, direction) and scan[side] >= SIDE_MIN_DISTANCE:
            candidates.append((min(scan[side], scan[diagonal]), direction))
    if not candidates:
        return None
    return max(candidates)[1]


def follow_side_omega(direction, left, right, goal_angle):
    # Girar a derecha deja normalmente el obstaculo a la IZQUIERDA.
    if direction == "RIGHT":
        side = left
        omega = SIDE_KP * (side - SIDE_DESIRED_DISTANCE)
    else:
        side = right
        omega = SIDE_KP * (SIDE_DESIRED_DISTANCE - side)
    # Pequeno sesgo hacia el objetivo; el LiDAR sigue siendo prioritario.
    omega += 0.05 * clamp(goal_angle, -1.0, 1.0)
    return clamp(omega, -NAVIGATION_TURN_SPEED, NAVIGATION_TURN_SPEED)


def planar_forward(node):
    # Vector unitario del frente del robot proyectado en el plano del suelo.
    up = axis_vector("+" + WORLD_UP_AXIS)
    orientation = np.array(node.getOrientation(), dtype=float).reshape((3, 3))
    forward = orientation.dot(axis_vector(ROBOT_FORWARD_AXIS))
    forward -= np.dot(forward, up) * up
    norm = float(np.linalg.norm(forward))
    return forward / norm if norm > 0.0001 else forward


def heading_delta(previous_forward, forward):
    # Angulo con signo (rad, + = izquierda) entre dos orientaciones consecutivas.
    up = axis_vector("+" + WORLD_UP_AXIS)
    return math.atan2(float(np.dot(up, np.cross(previous_forward, forward))), float(np.dot(previous_forward, forward)))


def robot_pose(node):
    # (x, y, yaw rad) para el mapa; el planificador asume Z hacia arriba.
    position = planar_position(node)
    return float(position[0]), float(position[1]), math.radians(robot_yaw_degrees(node))


def robot_yaw_degrees(node):
    forward = planar_forward(node)
    if WORLD_UP_AXIS == "Z":
        return math.degrees(math.atan2(forward[1], forward[0]))
    if WORLD_UP_AXIS == "Y":
        return math.degrees(math.atan2(-forward[2], forward[0]))
    return math.degrees(math.atan2(forward[0], forward[1]))


def normalize_destination(value, names):
    # Acepta "ENTREGA_3", "entrega 3", "Entrega-3", "3" o 3.
    text = str(value).strip().upper().replace(" ", "_").replace("-", "_")
    if text in names:
        return text
    if text.isdigit() and "ENTREGA_{}".format(text) in names:
        return "ENTREGA_{}".format(text)
    return None


# ===================================================
# INICIALIZACION
# ===================================================
robot = Supervisor()
time_step = int(robot.getBasicTimeStep())
robot_node = robot.getSelf()
if robot_node is None:
    raise RuntimeError("Activa supervisor TRUE en el nodo principal del MiR100")

motor_left_wheel = robot.getDevice("middle_left_wheel_joint")
motor_right_wheel = robot.getDevice("middle_right_wheel_joint")
motor_left_wheel.setPosition(float("inf"))
motor_right_wheel.setPosition(float("inf"))
motor_left_wheel.setVelocity(0.0)
motor_right_wheel.setVelocity(0.0)

front_lidar = robot.getDevice("front_lidar")
back_lidar = robot.getDevice("back_lidar")
front_lidar.enable(time_step)
back_lidar.enable(time_step)

depth_camera = robot.getDevice("depth_camera") if PROFUNDIDAD_ACTIVA else None
if depth_camera is not None:
    depth_camera.enable(time_step * PROFUNDIDAD_CADA_N_PASOS)
    print("CAMARA DE PROFUNDIDAD: {}x{}, {:.0f} grados, {:.2f}-{:.2f} m".format(
        depth_camera.getWidth(), depth_camera.getHeight(), math.degrees(depth_camera.getFov()),
        depth_camera.getMinRange(), depth_camera.getMaxRange()))
elif PROFUNDIDAD_ACTIVA:
    print("ADVERTENCIA: no hay 'depth_camera'; solo LiDAR (no ve obstaculos por encima de su plano).")
depth_sectors = {}
depth_hits = []
depth_points_xy = (np.zeros(0), np.zeros(0))
depth_view = None   # (x_camara, fov, alcance) de la ultima lectura valida de profundidad: permite borrar del mapa
occupancy_map = mapa_mod.Mapa()
if MEMORIA_MAPA_ACTIVA and os.path.isfile(MEMORIA_MAPA_ARCHIVO):
    try:
        occupancy_map.cargar(MEMORIA_MAPA_ARCHIVO)
        print("MEMORIA ESPACIAL CARGADA: {:.1f} m2 conocidos ({})".format(
            np.count_nonzero(occupancy_map.conocido()) * occupancy_map.resolucion ** 2, MEMORIA_MAPA_ARCHIVO))
    except Exception as error:  # noqa: BLE001 - un archivo roto no debe impedir arrancar
        occupancy_map = mapa_mod.Mapa()
        print("ADVERTENCIA: no se pudo cargar la memoria espacial ({}); se empieza con el mapa vacio".format(error))
navigator = planificador.Navegador(occupancy_map, PLAN_VELOCIDAD, PLAN_OMEGA)
if PLANIFICADOR_ACTIVO and WORLD_UP_AXIS != "Z":
    print("ADVERTENCIA: el planificador asume Z hacia arriba; se usa la navegacion reactiva.")
    PLANIFICADOR_ACTIVO = False
depth_warned_at = -1e9
depth_error_printed = False


def read_depth_image(device):
    # getRangeImage(data_type="buffer") devuelve un puntero ctypes a floats: se lee
    # sin convertir 921.600 valores a una lista de Python.
    pointer = device.getRangeImage(data_type="buffer")
    if not pointer:
        return None
    height, width = device.getHeight(), device.getWidth()
    return np.ctypeslib.as_array(pointer, shape=(height * width,)).reshape((height, width)).copy()

camera = robot.getDevice("camera")
camera.enable(time_step)
camera_width = camera.getWidth()
camera_height = camera.getHeight()

keyboard = Keyboard()
keyboard.enable(time_step)
model = YOLO(YOLO_MODEL)
person_model = None
YOLO_CONFIANZA_PERSONA = YOLO_CONFIANZA_PERSONA_YOLO11
for detector_file, detector_threshold in DETECTORES_PERSONAS:
    if os.path.isfile(os.path.join(os.path.dirname(os.path.abspath(__file__)), detector_file)):
        person_model = YOLO(detector_file)
        YOLO_CONFIANZA_PERSONA = detector_threshold
        print("DETECTOR DE PERSONAS: {} (umbral {})".format(detector_file, detector_threshold))
        break
else:
    print("ADVERTENCIA: no hay detector de personas (ver construir_detector_personas.py); se usa {} con umbral {}".format(
        YOLO_MODEL, YOLO_CONFIANZA_PERSONA_YOLO11))

destination_nodes = {}
for key, destination_def in DESTINATIONS.items():
    node = robot.getFromDef(destination_def)
    if node is not None:
        destination_nodes[key] = node
        print("DESTINO DISPONIBLE: {} -> {}".format(destination_def, node.getPosition()))
    else:
        print("DESTINO NO ENCONTRADO: {}".format(destination_def))

navigation_active = False
current_destination = None
current_destination_name = None
mode = MODE_GOAL
saved_mode = MODE_GOAL
person_detected = False
person_confidence = 0.0
people = []              # personas ubicadas en el marco del robot (personas.ubicar)
person_blocking = False  # una persona delante y cerca: frena el avance
person_near = False      # una persona cerca: velocidad reducida
wait_for_people = False  # la tarea pidio "esperar" ante personas
person_pause_until = None     # fin de la espera de PERSONA_ESPERA_S (tiempo de simulacion), o None
person_pause_target = None    # (x, y) en el mundo de la persona por la que se espera
person_last_request = 0.0     # ultima vez que se le pidio paso
person_stuck = False          # la ultima espera termino sin que la persona se fuera (luz naranja)
person_near_announced = False # ya sono el pitido por la persona cercana actual
alerts = avisos.Avisos(robot_node.getField("color"))
alerts.luz("normal")
lidar_points_xy = None
people_zones = []        # (x, y, t) en el mundo, para que el planificador las rodee
people_memory = []       # personas recordadas: dicts con x_mundo, y_mundo, t, fuente (ver remember_person)
vigilance = personas.VigilanciaPersonas(PERSONA_PARADA_M, PERSONA_ANGULO_VIGILANCIA, PERSONA_LIBRE_M, PERSONA_LIBRE_S)
person_phase = None           # espera por personas: None, "esperando" (zona ocupada) o "escaneando"
person_scan = None            # personas.EscaneoPersonas en curso
person_scan_forward = None    # frente del robot en el paso anterior del escaneo
person_scan_blocked_since = None
person_clear_count = 0
annotated_frame = None
last_frame = None        # ultimo fotograma BGR de la camara (para ver_camara)
camera_job = None        # orden ver_camara en curso: dict con trabajo, cliente, id, fotos, frente_previo
last_scan_photos = []    # fotos del ultimo escaneo de seguridad por personas (+45, -45, frente)
step_counter = 0
avoid_direction = None
avoid_attempts = 0
avoid_started = 0.0
avoid_start_position = None
manual_speed = 0.0
manual_omega = 0.0
scan = {"left": 0.0, "front_left": 0.0, "front": 0.0, "front_right": 0.0, "right": 0.0, "back": 0.0, "ok": False}

# Tareas: cada orden (teclado o puente) es una tarea con un final explicito:
# estado "exito", "fallo" o "cancelada", y un motivo legible por el agente.
task = None
last_task = None
task_options = {}         # opciones de la tarea en curso (velocidad, al_ver_persona, distancia_persona)
task_counter = 0
maneuver = None
safety_block = None
progress_position = None
progress_time = 0.0
lidar_bad_since = None
nav_blocked_since = None
person_since = None
person_warned = False

destination_by_name = {DESTINATIONS[key]: node for key, node in destination_nodes.items()}
# Pose de salida, para reiniciar_robot (evaluacion repetible: cada prueba arranca igual).
START_TRANSLATION = robot_node.getField("translation").getSFVec3f()
START_ROTATION = robot_node.getField("rotation").getSFRotation()

bridge = None
if PUENTE_ACTIVO:
    try:
        bridge = PuenteComandos(puerto=PUENTE_PUERTO)
        print("PUENTE DE COMANDOS: escuchando en 127.0.0.1:{}".format(bridge.puerto))
    except OSError as error:
        print("ADVERTENCIA: no se pudo abrir el puente en el puerto {} ({}). Solo teclado.".format(PUENTE_PUERTO, error))


def emit(event, data=None):
    if bridge is not None:
        bridge.emitir(event, robot.getTime(), data)


def robot_context():
    position = planar_position(robot_node)
    context = {
        "posicion": [round(float(position[0]), 2), round(float(position[1]), 2)],
        "orientacion_grados": round(robot_yaw_degrees(robot_node), 1),
        "modo": mode,
        "navegando": navigation_active,
        "destino": current_destination_name,
        "lidar": {k: round(scan[k], 2) for k in ("left", "front_left", "front", "front_right", "right", "back")},
        "lidar_ok": scan["ok"],
        "persona_detectada": person_detected,
        "personas": [{"holgura": round(p["holgura"], 2), "angulo": round(p["angulo"]), "fuente": p["fuente"],
                      "posicion": [round(p.get("x_mundo", 0.0), 2), round(p.get("y_mundo", 0.0), 2)]} for p in people],
        "obstaculos_altos": depth_hits,
        "mapa_conocido_m2": known_map_m2(),
    }
    if navigation_active and mode == MODE_PLAN and navigator.ruta:
        remaining = navigator.metros_restantes(robot_pose(robot_node))
        context["ruta_planificada_m"] = round(remaining, 2) if remaining is not None else None
    if current_destination is not None:
        context["distancia_destino"] = round(goal_geometry(robot_node, current_destination)[0], 2)
    return context


def start_task(kind, args, origin, options=None):
    global task, task_counter, task_options, person_stuck
    person_stuck = False
    if task is not None:
        finish_task("cancelada", "reemplazada", "Una nueva orden ({}) reemplazo a esta tarea".format(kind))
    task_counter += 1
    task_options = options or {}
    args = dict(args, **option_args(task_options)) if task_options else args
    task = {"tarea_id": task_counter, "tipo": kind, "args": args, "origen": origin, "estado": "en_curso", "inicio": round(robot.getTime(), 2)}
    emit("tarea_iniciada", dict(task))
    return task_counter


def finish_task(state, reason, detail=""):
    # Cierra la tarea en curso y avisa a los clientes con el contexto completo.
    global task, last_task
    if task is None:
        return
    task.update({"estado": state, "motivo": reason, "detalle": detail, "fin": round(robot.getTime(), 2), "contexto": robot_context()})
    last_task = task
    task = None
    print("TAREA {} {}: {} | {}".format(last_task["tarea_id"], state.upper(), reason, detail))
    emit("tarea_terminada", dict(last_task))


def stop_navigation():
    global navigation_active, current_destination, current_destination_name, mode, manual_speed, manual_omega
    navigator.detener()
    navigation_active = False
    current_destination = None
    current_destination_name = None
    mode = MODE_GOAL
    manual_speed = 0.0
    manual_omega = 0.0
    end_person_wait()
    finish_camera_job("cancelado: el robot recibio otra orden o se detuvo")


def end_person_wait():
    """Termina la espera por personas (se cancelo la tarea o se retoma)."""
    global person_pause_until, person_phase, person_scan, person_scan_blocked_since
    person_pause_until = None
    person_phase = None
    person_scan = None
    person_scan_blocked_since = None


def capture_photo(label):
    """Foto JPEG (base64) del fotograma actual con lo que el robot sabe en ese instante."""
    if last_frame is None:
        return None
    ok_jpeg, data = cv2.imencode(".jpg", last_frame, [cv2.IMWRITE_JPEG_QUALITY, CAMARA_JPEG_CALIDAD])
    if not ok_jpeg:
        return None
    x, y, yaw = robot_pose(robot_node)
    return {"etiqueta": label, "t": round(robot.getTime(), 2),
            "pose": [round(x, 2), round(y, 2), round(math.degrees(yaw), 1)],
            "personas": [{"holgura": round(p["holgura"], 2), "angulo": round(p["angulo"]), "fuente": p["fuente"],
                          "posicion": [round(p.get("x_mundo", 0.0), 2), round(p.get("y_mundo", 0.0), 2)]} for p in people],
            "jpeg_base64": base64.b64encode(data.tobytes()).decode("ascii")}


def finish_camera_job(note=None):
    """Responde la orden ver_camara en curso con las fotos que haya."""
    global camera_job
    if camera_job is None:
        return
    job, camera_job = camera_job, None
    result = {"modo": job["trabajo"].modo, "fotos": [f for f in job["fotos"] if f],
              "incompleto": job["trabajo"].incompleto or note is not None}
    if note:
        result["nota"] = note
    elif job["trabajo"].incompleto:
        result["nota"] = "No se pudo completar en {:.0f} s (giro bloqueado por la seguridad?); van las fotos que hubo.".format(
            camara_agente.TIEMPO_MAXIMO_S)
    bridge.responder(job["cliente"], job["id"], True, result)


def refresh_people_with_lidar():
    """Una persona recordada sigue presente mientras el LiDAR tenga ecos donde estaba (sus piernas),
    aunque la camara ya no la vea: fuera de su campo de vision (a los lados) o un fallo del detector.
    Las posiciones estimadas solo por tamano no se refrescan: podrian caer sobre una pared. Y el LiDAR solo
    la mantiene PERSONA_RASTRO_MAX_S tras la ultima vez que la camara la vio: una deteccion falsa junto a
    una caja no bloquea para siempre; despues, el escaneo de 180 grados vuelve a mirar con la camara."""
    if not people_memory:
        return
    xs, ys = lidar.puntos_xy(front_lidar.getLayerRangeImage(0), back_lidar.getLayerRangeImage(0),
                             front_lidar.getMaxRange(), back_lidar.getMaxRange(), math.degrees(front_lidar.getFov()))
    if len(xs) == 0:
        return
    x, y, yaw = robot_pose(robot_node)
    c, s_ = math.cos(yaw), math.sin(yaw)
    wx, wy = x + c * xs - s_ * ys, y + s_ * xs + c * ys
    now_t = robot.getTime()
    for known in people_memory:
        if not known["fuente"].startswith("tamano") and now_t - known.get("t_camara", known["t"]) <= PERSONA_RASTRO_MAX_S and np.any(np.hypot(wx - known["x_mundo"], wy - known["y_mundo"]) < PERSONA_RASTRO_M):
            known["t"] = now_t


def begin_person_wait(nearest):
    """Detiene la tarea en curso por una persona en la zona de seguridad y avisa por que."""
    global mode, saved_mode, person_pause_until, person_since, person_warned, person_pause_target, person_last_request
    global person_phase, person_scan
    now_t = robot.getTime()
    person_pause_until = now_t + task_options.get("espera_persona_s", PERSONA_ESPERA_S)
    person_phase = "esperando"
    person_scan = None
    if mode != MODE_WAIT_PERSON:
        saved_mode = mode
        mode = MODE_WAIT_PERSON
    person_since = now_t
    person_warned = True
    person_pause_target = (nearest["x_mundo"], nearest["y_mundo"]) if nearest else None
    person_last_request = now_t
    alerts.pitido()
    alerts.decir(FRASE_PEDIR_PASO)
    report_person_stop(nearest, True)


def report_person_stop(nearest, waiting):
    """Imprime y emite (evento persona_cerca) por que se detuvo el robot."""
    if nearest:
        where = "Persona a {:.2f} m (angulo {:.0f}, en ({:.2f}, {:.2f}) [{}])".format(
            nearest["holgura"], nearest["angulo"], nearest["x_mundo"], nearest["y_mundo"], nearest["fuente"])
    else:
        where = "Persona"
    detail = "{} a menos de {:.1f} m delante o a los lados: el robot se detuvo{}".format(
        where, PERSONA_PARADA_M,
        "; sigue solo cuando no haya nadie a menos de {:.1f} m y un escaneo de 180 grados lo confirme (espera maximo {:.0f} s)".format(
            PERSONA_LIBRE_M, task_options.get("espera_persona_s", PERSONA_ESPERA_S)) if waiting else "")
    print("PARADA POR PERSONA: " + detail)
    data = {"tarea_id": task["tarea_id"] if task else None, "motivo": "persona_en_zona_de_seguridad",
            "distancia_parada_m": PERSONA_PARADA_M, "distancia_libre_m": PERSONA_LIBRE_M, "espera_s": task_options.get("espera_persona_s", PERSONA_ESPERA_S) if waiting else 0, "detalle": detail}
    if nearest:
        data.update({"holgura": round(nearest["holgura"], 2), "angulo": round(nearest["angulo"]), "fuente": nearest["fuente"],
                     "posicion": [round(nearest["x_mundo"], 2), round(nearest["y_mundo"], 2)]})
    emit("persona_cerca", data)


def remember_person(person):
    """Guarda o actualiza una persona detectada (posicion en el mundo)."""
    now_t = robot.getTime()
    for known in people_memory:
        if math.hypot(known["x_mundo"] - person["x_mundo"], known["y_mundo"] - person["y_mundo"]) < PERSONA_FUSION_M:
            known.update({"x_mundo": person["x_mundo"], "y_mundo": person["y_mundo"], "t": now_t, "t_camara": now_t,
                          "fuente": person["fuente"]})
            return
    people_memory.append({"x_mundo": person["x_mundo"], "y_mundo": person["y_mundo"], "t": now_t, "t_camara": now_t,
                          "fuente": person["fuente"]})


def remembered_people():
    """Personas vistas en los ultimos PERSONA_RECUERDO_S, con holgura y angulo desde la pose actual."""
    now_t = robot.getTime()
    people_memory[:] = [k for k in people_memory if now_t - k["t"] <= PERSONA_RECUERDO_S]
    x, y, yaw = robot_pose(robot_node)
    c, s_ = math.cos(yaw), math.sin(yaw)
    result = []
    for k in people_memory:
        dx, dy = k["x_mundo"] - x, k["y_mundo"] - y
        rx, ry = c * dx + s_ * dy, -s_ * dx + c * dy
        clearance = math.hypot(max(abs(rx) - lidar.MEDIO_LARGO, 0.0), max(abs(ry) - lidar.MEDIO_ANCHO, 0.0))
        result.append(dict(k, holgura=clearance, angulo=math.degrees(math.atan2(ry, rx)),
                           visto_hace=round(now_t - k["t"], 1)))
    return result


def parse_task_options(args):
    """Opciones opcionales de una orden de movimiento. Lanza ValueError si son invalidas."""
    options = {"al_ver_persona": "continuar", "distancia_persona": DISTANCIA_PERSONA_DEFECTO, "velocidad": PLAN_VELOCIDAD}
    if args.get("al_ver_persona") is not None:
        value = str(args["al_ver_persona"]).strip().lower()
        if value not in OPCIONES_AL_VER_PERSONA:
            raise ValueError("al_ver_persona debe ser una de: {}".format(", ".join(OPCIONES_AL_VER_PERSONA)))
        options["al_ver_persona"] = value
    if args.get("distancia_persona") is not None:
        options["distancia_persona"] = max(0.3, min(10.0, float(args["distancia_persona"])))
    if args.get("velocidad") is not None:
        options["velocidad"] = max(VELOCIDAD_MIN, min(VELOCIDAD_MAX_ORDEN, float(args["velocidad"])))
    if args.get("espera_persona_s") is not None:
        options["espera_persona_s"] = max(ESPERA_PERSONA_MIN_S, min(ESPERA_PERSONA_MAX_S, float(args["espera_persona_s"])))
    return options


def option_args(options):
    # Solo lo que difiere del comportamiento por defecto, para mostrarlo en la tarea.
    defaults = {"al_ver_persona": "continuar", "distancia_persona": DISTANCIA_PERSONA_DEFECTO, "velocidad": PLAN_VELOCIDAD}
    return {k: v for k, v in options.items() if v != defaults.get(k)}


def start_navigation(name, target=None):
    # name: DEF de una entrega, o etiqueta de un punto (target dado en coordenadas).
    global navigation_active, current_destination, current_destination_name, mode, saved_mode
    global avoid_attempts, manual_speed, manual_omega, maneuver, progress_position, progress_time, lidar_bad_since
    global nav_blocked_since
    maneuver = None
    lidar_bad_since = None
    nav_blocked_since = None
    current_destination = planar_position(destination_by_name[name]) if target is None else target
    current_destination_name = name
    navigation_active = True
    base_mode = MODE_PLAN if PLANIFICADOR_ACTIVO else MODE_GOAL
    mode = MODE_WAIT_PERSON if person_blocking and base_mode != MODE_PLAN else base_mode
    saved_mode = base_mode
    if person_pause_until is not None and robot.getTime() < person_pause_until:
        mode = MODE_WAIT_PERSON  # una orden nueva tambien respeta la espera por persona en curso
    if PLANIFICADOR_ACTIVO:
        navigator.iniciar((float(current_destination[0]), float(current_destination[1])))
        navigator.velocidad_max = task_options.get("velocidad", PLAN_VELOCIDAD)
    avoid_attempts = 0
    manual_speed = 0.0
    manual_omega = 0.0
    progress_position = planar_position(robot_node)
    progress_time = robot.getTime()
    finish_camera_job("cancelado: el robot empezo a navegar")
    print("\nINICIANDO RUTA: {}".format(name))


def route_length(target):
    """Metros de ruta A* desde la pose actual hasta target (x, y) con el mapa actual, o None."""
    probe = planificador.Navegador(occupancy_map, PLAN_VELOCIDAD, PLAN_OMEGA)
    probe.iniciar(target)
    pose = robot_pose(robot_node)
    cells = probe.planificar(pose)
    if cells is None:
        return None
    points = [(pose[0], pose[1])] + [occupancy_map.centro(f, c) for f, c in cells]
    return float(sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:])))


def known_map_m2():
    return round(float(np.count_nonzero(occupancy_map.conocido())) * occupancy_map.resolucion ** 2, 1)


def start_maneuver(kind, amount):
    global maneuver, manual_speed, manual_omega, mode, saved_mode
    stop_navigation()
    if person_pause_until is not None and robot.getTime() < person_pause_until:
        saved_mode, mode = mode, MODE_WAIT_PERSON  # respeta la espera por persona en curso
    manual_speed = 0.0
    manual_omega = 0.0
    maneuver = {"tipo": kind, "objetivo": amount, "hecho": 0.0, "inicio": robot.getTime(),
                "posicion_inicial": planar_position(robot_node), "frente_previo": planar_forward(robot_node),
                "bloqueado_desde": None}


def handle_command(client, message):
    global maneuver, camera_job, person_phase, person_scan, person_scan_forward, person_scan_blocked_since
    global last_scan_photos, people_memory, people, vigilance, manual_speed, manual_omega
    cmd = message["cmd"]
    args = message.get("args", {})
    request_id = message.get("id")

    def ok(result=None):
        bridge.responder(client, request_id, True, result)

    def fail(error):
        bridge.responder(client, request_id, False, error=error)

    try:
        if cmd == "estado":
            ok({"contexto": robot_context(), "tarea": task, "ultima_tarea": last_task,
                "maniobra": None if maneuver is None else {"tipo": maneuver["tipo"], "objetivo": maneuver["objetivo"], "hecho": round(maneuver["hecho"], 3)}})
        elif cmd == "destinos":
            here = planar_position(robot_node)
            ok({"destinos": [{"nombre": name, "posicion": [round(float(p[0]), 2), round(float(p[1]), 2)],
                              "distancia": round(float(np.linalg.norm(p - here)), 2)}
                             for name, p in ((n, planar_position(node)) for n, node in destination_by_name.items())]})
        elif cmd == "escanear":
            ok({"lidar": {k: round(scan[k], 2) for k in ("left", "front_left", "front", "front_right", "right", "back")},
                "lidar_ok": scan["ok"], "frente_libre": forward_corridor_clear(scan),
                "puede_girar_izquierda": turn_clearance(scan, "LEFT"), "puede_girar_derecha": turn_clearance(scan, "RIGHT"),
                "lado_sugerido_para_evadir": choose_avoid_direction(scan), "persona_detectada": person_detected,
                "obstaculos_altos": depth_hits,
                "nota": "Holgura en metros desde el borde del robot; 0.0 = sin lecturas validas (se trata como bloqueado). "
                        "Combina LiDAR (plano a 0.19 m) y camara de profundidad (al frente, hasta 1.95 m); "
                        "obstaculos_altos = sectores donde la profundidad vio algo mas cerca que el LiDAR (p. ej. una mesa)."})
        elif cmd == "volcar_camara":
            # Diagnostico: guarda la imagen de la camara y lo que YOLO detecta en ella.
            path = str(args.get("ruta", ""))
            if not path.endswith(".png"):
                fail("'ruta' debe terminar en .png")
                return
            raw = camera.getImage()
            if not raw:
                fail("La camara no tiene imagen")
                return
            img = cv2.cvtColor(np.frombuffer(raw, dtype=np.uint8).reshape((camera_height, camera_width, 4)), cv2.COLOR_BGRA2BGR)
            res = model.predict(img, conf=0.10, verbose=False)
            found = [{"clase": res[0].names[int(b.cls[0])], "confianza": round(float(b.conf[0]), 2),
                      "caja": [round(v) for v in b.xyxy[0].tolist()]} for b in res[0].boxes] if res else []
            cv2.imwrite(path, img if args.get("cruda") else (res[0].plot() if res else img))
            ok({"ruta": path, "tamano": [camera_width, camera_height], "detecciones": found,
                "personas_en_uso": [{"holgura": round(p["holgura"], 2), "fuente": p["fuente"]} for p in people]})
        elif cmd == "volcar_mapa":
            # Diagnostico: guarda las capas del mapa (.npz) para ver que bloquea las rutas.
            path = str(args.get("ruta", ""))
            if not path.endswith(".npz"):
                fail("'ruta' debe terminar en .npz")
                return
            np.savez(path, log_odds=occupancy_map.log_odds, alto=occupancy_map.alto, ocupado=occupancy_map.ocupado(),
                     origen=np.array([occupancy_map.x_min, occupancy_map.y_min]), resolucion=occupancy_map.resolucion)
            ok({"ruta": path, "contexto": robot_context()})
        elif cmd == "volcar_profundidad":
            # Diagnostico: guarda la imagen de profundidad cruda (.npy) para calibrar.
            if depth_camera is None:
                fail("No hay camara de profundidad")
                return
            path = str(args.get("ruta", ""))
            if not path.endswith(".npy"):
                fail("'ruta' debe terminar en .npy")
                return
            image = read_depth_image(depth_camera)
            if image is None:
                fail("La camara de profundidad aun no tiene imagen")
                return
            np.save(path, image)
            ok({"ruta": path, "contexto": robot_context()})
        elif cmd == "ir_a":
            name = normalize_destination(args.get("destino", ""), destination_by_name)
            if name is None:
                fail("Destino desconocido '{}'. Disponibles: {}".format(args.get("destino"), ", ".join(sorted(destination_by_name))))
                return
            task_id = start_task("ir_a", {"destino": name}, "puente", parse_task_options(args))
            start_navigation(name)
            ok({"tarea_id": task_id, "destino": name})
        elif cmd == "ruta":
            # Distancia por ruta (A* sobre el mapa actual) hasta un destino o un punto, sin moverse.
            if "destino" in args:
                name = normalize_destination(args.get("destino", ""), destination_by_name)
                if name is None:
                    fail("Destino desconocido '{}'. Disponibles: {}".format(args.get("destino"), ", ".join(sorted(destination_by_name))))
                    return
                goal = planar_position(destination_by_name[name])
                label = name
            else:
                goal = np.array([float(args.get("x")), float(args.get("y")), 0.0])
                label = "PUNTO({:.2f}, {:.2f})".format(goal[0], goal[1])
            here = planar_position(robot_node)
            meters = route_length((float(goal[0]), float(goal[1])))
            ok({"destino": label, "hay_ruta": meters is not None,
                "metros_por_ruta": None if meters is None else round(meters, 2),
                "metros_en_linea_recta": round(float(np.linalg.norm(goal - here)), 2),
                "mapa_conocido_m2": known_map_m2()})
        elif cmd == "ir_a_punto":
            # Punto intermedio (waypoint) en coordenadas del mundo, para rodear obstaculos.
            x, y = float(args.get("x")), float(args.get("y"))
            if not (math.isfinite(x) and math.isfinite(y)) or abs(x) > PUNTO_MAX_COORDENADA or abs(y) > PUNTO_MAX_COORDENADA:
                fail("'x' e 'y' deben ser numeros finitos de como maximo {} en valor absoluto".format(PUNTO_MAX_COORDENADA))
                return
            up = axis_vector("+" + WORLD_UP_AXIS)
            target = np.array([x, y, 0.0]) if WORLD_UP_AXIS == "Z" else np.array([x, 0.0, y])
            target = target - np.dot(target, up) * up
            label = "PUNTO({:.2f}, {:.2f})".format(x, y)
            task_id = start_task("ir_a_punto", {"x": x, "y": y}, "puente", parse_task_options(args))
            start_navigation(label, target)
            ok({"tarea_id": task_id, "destino": label})
        elif cmd in ("girar", "avanzar"):
            key, limit = ("grados", MANIOBRA_MAX_GRADOS) if cmd == "girar" else ("metros", MANIOBRA_MAX_METROS)
            amount = float(args.get(key, 0.0))
            if amount == 0.0 or abs(amount) > limit:
                fail("'{}' debe ser distinto de 0 y como maximo {} en valor absoluto".format(key, limit))
                return
            task_id = start_task(cmd, {key: amount}, "puente", parse_task_options(args))
            start_maneuver(cmd, math.radians(amount) if cmd == "girar" else amount)
            ok({"tarea_id": task_id, key: amount})
        elif cmd == "ver_camara":
            # Fotos para el agente. "actual" responde ya; "rafaga" y "barrido" responden al terminar.
            mode_arg = str(args.get("modo", "actual")).strip().lower()
            if camera_job is not None:
                fail("Ya hay una orden ver_camara en curso; espera su respuesta")
                return
            if last_frame is None:
                fail("La camara aun no tiene imagen")
                return
            if mode_arg == "barrido" and (navigation_active or maneuver is not None or mode == MODE_WAIT_PERSON):
                # Con una tarea en marcha el robot no gira para el agente: se dan las fotos del ultimo
                # escaneo de seguridad (si hubo) y una del frente ahora.
                photos = [dict(f, etiqueta="{} (escaneo de seguridad, hace {:.0f} s)".format(f["etiqueta"], robot.getTime() - f["t"]))
                          for f in last_scan_photos] + [capture_photo("frente, ahora")]
                ok({"modo": "barrido", "fotos": [f for f in photos if f], "incompleto": not last_scan_photos,
                    "nota": "El robot esta en una tarea y no gira para fotografiar: van las fotos del ultimo escaneo de "
                            "seguridad por personas (si hubo) y una del frente. Para un barrido nuevo, parar antes."})
                return
            job = camara_agente.TrabajoCamara(mode_arg, robot.getTime(), args.get("n", 4), args.get("intervalo_s", 0.5),
                                              PERSONA_ESCANEO_OMEGA)
            if mode_arg == "barrido":
                manual_speed = manual_omega = 0.0
            camera_job = {"trabajo": job, "cliente": client, "id": request_id, "fotos": [],
                          "frente_previo": planar_forward(robot_node)}
            return  # responde finish_camera_job()
        elif cmd == "reverificar_personas":
            # El agente pide volver a mirar (p. ej. vio en las fotos que no hay nadie): se olvida lo que
            # la CAMARA no confirmo en el ultimo segundo y empieza el escaneo de 180 grados ya. Si la
            # camara ve a alguien a menos de PERSONA_LIBRE_M en el escaneo, el robot sigue esperando.
            if task is None or person_pause_until is None or mode != MODE_WAIT_PERSON:
                fail("No hay ninguna espera por personas en curso")
                return
            now_t = robot.getTime()
            before = len(people_memory)
            people_memory[:] = [k for k in people_memory if now_t - k.get("t_camara", k["t"]) <= 1.0]
            vigilance.ocupada = False
            person_phase = "escaneando"
            person_scan = personas.EscaneoPersonas(PERSONA_ESCANEO_GRADOS, PERSONA_ESCANEO_OMEGA)
            person_scan_forward = planar_forward(robot_node)
            person_scan_blocked_since = None
            last_scan_photos = []
            print("REVERIFICACION PEDIDA: escaneo de 180 grados ya ({} personas no confirmadas por la camara olvidadas)".format(
                before - len(people_memory)))
            emit("escaneo_personas", {"tarea_id": task["tarea_id"], "reverificacion": True,
                                      "detalle": "Reverificacion pedida: escaneo de 180 grados; el robot sigue solo si su camara no ve a nadie a menos de {:.1f} m.".format(PERSONA_LIBRE_M)})
            ok({"iniciado": True, "personas_olvidadas": before - len(people_memory),
                "detalle": "El resultado llega como evento: persona_se_aparto (sigue) o persona_durante_escaneo (sigue esperando)."})
        elif cmd == "olvidar_obstaculos_recientes":
            radius = max(0.5, min(8.0, float(args.get("radio_m", 3.0))))
            seconds = max(5.0, min(600.0, float(args.get("segundos", 120.0))))
            x, y, _ = robot_pose(robot_node)
            forgotten = occupancy_map.olvidar_recientes(x, y, radius, robot.getTime() - seconds)
            navigator.replanificar_ya()
            print("OBSTACULOS RECIENTES OLVIDADOS: {} celdas a menos de {:.1f} m marcadas en los ultimos {:.0f} s".format(
                forgotten, radius, seconds))
            ok({"celdas_olvidadas": forgotten, "radio_m": radius, "segundos": seconds,
                "detalle": "Lo que siga ahi lo vuelven a marcar los sensores en la siguiente lectura."})
        elif cmd == "reiniciar_robot":
            # Solo simulacion (evaluacion repetible): vuelve a la pose de salida con el mapa y la memoria vacios.
            finish_task("cancelada", "reiniciado", "El robot se reinicio a la pose de salida")
            stop_navigation()
            maneuver = None
            robot_node.getField("translation").setSFVec3f(START_TRANSLATION)
            robot_node.getField("rotation").setSFRotation(START_ROTATION)
            robot_node.resetPhysics()
            occupancy_map.log_odds[...] = 0.0
            occupancy_map.alto[...] = 0.0
            occupancy_map.ocupado_desde[...] = -np.inf
            people_memory[:] = []
            people = []
            vigilance = personas.VigilanciaPersonas(PERSONA_PARADA_M, PERSONA_ANGULO_VIGILANCIA, PERSONA_LIBRE_M, PERSONA_LIBRE_S)
            last_scan_photos = []
            print("ROBOT REINICIADO A LA POSE DE SALIDA")
            ok({"reiniciado": True, "posicion": [round(START_TRANSLATION[0], 2), round(START_TRANSLATION[1], 2)]})
        elif cmd == "parar":
            had_task = task is not None
            finish_task("cancelada", "parar", "Cancelada por orden 'parar'")
            stop_navigation()
            maneuver = None
            ok({"detenido": True, "habia_tarea": had_task})
        else:
            fail("Comando desconocido '{}'. Comandos: estado, destinos, escanear, ruta, ir_a, ir_a_punto, girar, avanzar, parar, "
                 "ver_camara, reverificar_personas, olvidar_obstaculos_recientes, reiniciar_robot, volcar_profundidad".format(cmd))
    except (TypeError, ValueError) as error:
        fail("Argumentos invalidos para '{}': {}".format(cmd, error))
    except Exception as error:  # noqa: BLE001 - un error en una orden no debe tumbar el controlador
        print("ERROR EN EL COMANDO '{}':\n{}".format(cmd, traceback.format_exc()))
        fail("Error interno del controlador en '{}': {}: {}".format(cmd, type(error).__name__, error))


print("\nMiR100: YOLO + LiDAR + profundidad + mapa A*")
print("VERSION DEL CONTROLADOR: " + VERSION_CONTROLADOR)
print("Teclas 1/2/3: destino | 0 o ESPACIO: cancelar | Flechas: control manual | G: guardar mapa")
print("Evasion: regla local con LiDAR (lado con mas espacio libre)")
print("PRECAUCION: prueba inicial en simulacion despejada, velocidad baja\n")

# ===================================================
# BUCLE PRINCIPAL
# ===================================================
while robot.step(time_step) != -1:
    step_counter += 1
    scan = read_lidar_distances(front_lidar, back_lidar)
    if depth_camera is not None:
        if step_counter % PROFUNDIDAD_CADA_N_PASOS == 0:
            try:
                depth_image = read_depth_image(depth_camera)
                if depth_image is not None:
                    px, py, pz = profundidad.puntos_obstaculo_xyz(
                        depth_image, depth_camera.getFov(), depth_camera.getMinRange(), depth_camera.getMaxRange())
                    depth_points_xy = (px, py)
                    depth_view = (profundidad.POSICION_CAMARA[0], depth_camera.getFov(), depth_camera.getMaxRange())
                    depth_sectors = profundidad.holgura_por_sector(*profundidad.holguras_de_puntos(px, py, pz))
            except Exception as error:
                depth_sectors = {}
                depth_view = None
                if not depth_error_printed:
                    depth_error_printed = True
                    print("ERROR PROFUNDIDAD (se sigue solo con LiDAR): {}".format(error))
        scan, depth_hits = profundidad.combinar(scan, depth_sectors)
        if depth_hits and task is not None and robot.getTime() - depth_warned_at > OBSTACULO_ALTO_AVISO_SEGUNDOS:
            depth_warned_at = robot.getTime()
            emit("obstaculo_alto", {"tarea_id": task["tarea_id"], "sectores": depth_hits,
                                    "detalle": "La camara de profundidad ve un obstaculo por encima del plano del LiDAR (por ejemplo una mesa)."})
    # El mapa se construye siempre (tambien sin tarea): es la memoria del entorno.
    if step_counter % MAPA_CADA_N_PASOS == 0:
        try:
            pose = robot_pose(robot_node)
            # Las personas recordadas no entran al mapa: al caminar dejarian un rastro de "obstaculos"
            # (sus piernas en el LiDAR, su cuerpo en la profundidad) que cerraba pasillos (sin_ruta).
            people_out = [(k["x_mundo"], k["y_mundo"], PERSONA_EXCLUSION_MAPA_M) for k in people_memory
                          if robot.getTime() - k["t"] <= PERSONA_RECUERDO_S]
            for lidar_device, first_angle, position in ((front_lidar, lidar.PRIMER_ANGULO_FRONTAL, lidar.POSICION_FRONTAL),
                                                        (back_lidar, lidar.PRIMER_ANGULO_TRASERO, lidar.POSICION_TRASERO)):
                occupancy_map.actualizar_lidar(pose, lidar_device.getLayerRangeImage(0), first_angle, position,
                                               lidar_device.getMaxRange(), math.degrees(lidar_device.getFov()),
                                               excluir=people_out, t=robot.getTime())
            occupancy_map.actualizar_alto(pose, *depth_points_xy, excluir=people_out, despejar=depth_view, t=robot.getTime())
        except Exception as error:
            print("ERROR MAPA: {}".format(error))
    left_distance = scan["left"]
    front_left_distance = scan["front_left"]
    front_distance = scan["front"]
    front_right_distance = scan["front_right"]
    right_distance = scan["right"]
    back_distance = scan["back"]
    lidar_ok = scan["ok"]

    # YOLO analiza todas las clases COCO: las personas activan STOP; los demas
    # objetos solo se etiquetan. El LiDAR determina si el espacio es transitable.
    image = camera.getImage()
    if image:
        frame = np.frombuffer(image, dtype=np.uint8).reshape((camera_height, camera_width, 4))
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        last_frame = frame
        if step_counter % YOLO_EVERY_N_STEPS == 0:
            try:
                person_threshold = YOLO_CONFIANZA_PERSONA if person_model is not None else YOLO_CONFIANZA_PERSONA_YOLO11
                results = model.predict(frame, conf=YOLO_CONFIDENCE if person_model is not None else person_threshold, verbose=False)
                boxes = results[0].boxes if results else None
                if person_model is not None:
                    person_results = person_model.predict(frame, conf=person_threshold, verbose=False)
                    candidate_boxes = list(person_results[0].boxes) if person_results else []
                else:
                    candidate_boxes = [b for b in (boxes or []) if int(b.cls[0]) == 0]
                # Una persona de pie es mas alta que ancha: descarta recuadros chatos (falsos positivos).
                person_boxes = []
                for b in candidate_boxes:
                    x1, y1, x2, y2 = b.xyxy[0].tolist()
                    if (y2 - y1) >= PERSONA_PROPORCION_MIN * max(1.0, x2 - x1):
                        person_boxes.append(b)
                person_detected = False
                person_confidence = 0.0
                seen_before = bool(people)
                people = []
                lidar_points_xy = None
                if person_boxes:
                    for detected_box in person_boxes:
                        confidence = float(detected_box.conf[0])
                        person_detected = True
                        person_confidence = max(person_confidence, confidence)
                        if lidar_points_xy is None:
                            lidar_points_xy = lidar.puntos_xy(front_lidar.getLayerRangeImage(0), back_lidar.getLayerRangeImage(0),
                                                              front_lidar.getMaxRange(), back_lidar.getMaxRange(),
                                                              math.degrees(front_lidar.getFov()))
                        located = personas.ubicar(detected_box.xyxy[0].tolist(), camera_width, camera_height,
                                                  camera.getFov(), depth_points_xy, lidar_points_xy)
                        located["confianza"] = confidence
                        people.append(located)
                # "esperar": cualquier persona delante dentro de distancia_persona detiene el avance.
                wait_for_people = task is not None and task_options.get("al_ver_persona") == "esperar"
                stop_distance = task_options.get("distancia_persona", PERSONA_PARADA_FRENTE_M) if wait_for_people else PERSONA_PARADA_FRENTE_M
                person_blocking = any(p["holgura"] < stop_distance and abs(p["angulo"]) <= PERSONA_ANGULO_FRENTE for p in people)
                person_near = any(p["holgura"] < PERSONA_LENTO_M for p in people)
                # Zonas para el planificador, en el mundo; se olvidan si no se ven por un rato.
                pose_now = robot_pose(robot_node)
                people_zones = [z for z in people_zones if robot.getTime() - z[2] < PERSONA_MEMORIA_S]
                for p in people:
                    wx, wy = mapa_mod.robot_a_mundo(pose_now, p["x"], p["y"])
                    p["x_mundo"], p["y_mundo"] = wx, wy
                    people_zones.append((wx, wy, robot.getTime()))
                # Memoria de personas en el mundo: siguen contando aunque salgan de la camara
                # (al pasar a su lado ya no se ven, y ahi es cuando mas cerca estan).
                for p in people:
                    remember_person(p)
                # "detenerse": la orden termina en cuanto se ve una persona dentro de distancia_persona.
                if task is not None and task_options.get("al_ver_persona") == "detenerse":
                    seen = [p for p in people if p["holgura"] <= task_options.get("distancia_persona", DISTANCIA_PERSONA_DEFECTO)]
                    if seen:
                        nearest = min(seen, key=lambda p: p["holgura"])
                        finish_task("detenida", "persona_a_la_vista", "Detenido como se pidio: persona a {:.2f} m, angulo {:.0f}, en ({:.2f}, {:.2f}) [{}]".format(
                            nearest["holgura"], nearest["angulo"], nearest["x_mundo"], nearest["y_mundo"], nearest["fuente"]))
                        stop_navigation()
                        maneuver = None
                # Solo con al_ver_persona="rodear" la persona es una zona que la ruta evita. Por defecto
                # ("continuar") la ruta NO cambia: las zonas tapaban pasillos (sobre todo con distancias
                # estimadas por tamano) y el robot nunca se acercaba; la seguridad la cubre la parada a 1 m.
                avoid_people = task is not None and task_options.get("al_ver_persona") == "rodear"
                navigator.fijar_zonas([(x, y, PERSONA_ZONA_RADIO) for x, y, _ in people_zones[-6:]] if avoid_people else [])
                if people and not seen_before and task is not None:
                    nearest = min(people, key=lambda p: p["holgura"])
                    emit("persona_detectada", {"tarea_id": task["tarea_id"], "holgura": round(nearest["holgura"], 2),
                                               "angulo": round(nearest["angulo"]), "fuente": nearest["fuente"],
                                               "posicion": [round(nearest["x_mundo"], 2), round(nearest["y_mundo"], 2)],
                                               "al_ver_persona": task_options.get("al_ver_persona", "continuar")})
                annotated_frame = results[0].plot() if results else frame
                # Personas detectadas y la distancia que mide el robot, sobre la ventana de YOLO.
                if people:
                    for b, p in zip(person_boxes, people):
                        x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
                        stops = bool(vigilance.en_zona([p]))
                        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 0, 255) if stops else (0, 200, 0), 2)
                        cv2.putText(annotated_frame, "{:.2f} m [{}]{}".format(p["holgura"], p["fuente"], " STOP" if stops else ""),
                                    (x1, max(15, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                    (0, 0, 255) if stops else (0, 200, 0), 2, cv2.LINE_AA)
                if person_blocking:
                    person_clear_count = 0
                else:
                    person_clear_count += 1
            except Exception:  # noqa: BLE001 - la vision no debe tumbar el controlador
                print("ERROR EN YOLO/PERSONAS (se sigue con LiDAR y profundidad):\n{}".format(traceback.format_exc()))
        cv2.imshow("MiR100 - YOLO todas las clases", annotated_frame if annotated_frame is not None else frame)
        cv2.waitKey(1)

    # Leer todas las teclas; ultimo evento tiene prioridad.
    key = keyboard.getKey()
    while True:
        next_key = keyboard.getKey()
        if next_key == -1:
            break
        key = next_key

    if key in destination_nodes:
        start_task("ir_a", {"destino": DESTINATIONS[key]}, "teclado")
        start_navigation(DESTINATIONS[key])
    elif key == ord("0") or key == ord(" "):
        finish_task("cancelada", "teclado", "Cancelada con la tecla 0/Espacio")
        stop_navigation()
        maneuver = None
        print("NAVEGACION CANCELADA: STOP")
    elif key == ord("G") or key == ord("g"):
        try:
            occupancy_map.guardar(MEMORIA_MAPA_ARCHIVO)
            print("MEMORIA ESPACIAL GUARDADA: {} m2 conocidos ({})".format(known_map_m2(), MEMORIA_MAPA_ARCHIVO))
        except OSError as error:
            print("ERROR AL GUARDAR LA MEMORIA ESPACIAL: {}".format(error))
    elif not navigation_active and maneuver is None:
        if key == Keyboard.UP:
            manual_speed = min(SPEED_MAX, manual_speed + SPEED_INCREMENT)
        elif key == Keyboard.DOWN:
            manual_speed = max(SPEED_MIN, manual_speed - SPEED_INCREMENT)
        elif key == Keyboard.LEFT:
            manual_omega = min(ANGULAR_SPEED_MAX, manual_omega + ANGULAR_SPEED_INCREMENT)
        elif key == Keyboard.RIGHT:
            manual_omega = max(-ANGULAR_SPEED_MAX, manual_omega - ANGULAR_SPEED_INCREMENT)

    # PRIORIDAD (cada paso, con las personas RECORDADAS y refrescadas por el LiDAR): una persona delante
    # o a los lados a menos de PERSONA_PARADA_M detiene al robot AL INSTANTE, sea cual sea la orden
    # (tambien sin tarea), y se avisa por que. La tarea sigue solo tras la zona libre y el escaneo.
    refresh_people_with_lidar()
    tracked = remembered_people()
    vigilance_action, nearest = vigilance.actualizar(tracked, robot.getTime())
    moving_task = task is not None and (navigation_active or maneuver is not None)
    # Con una persona cerca solo se permite alejarse: girar en el sitio o retroceder si todos estan
    # delante (personas.maniobra_que_aleja). Cualquier otra orden espera, como siempre.
    escape_ok = False
    if maneuver is not None and not navigation_active and (vigilance.ocupada or vigilance_action == "detener"):
        escape_ok, escape_reason = personas.maniobra_que_aleja(maneuver["tipo"], maneuver["objetivo"], vigilance.cerca(tracked))
        if escape_ok and not maneuver.get("escape_avisado"):
            maneuver["escape_avisado"] = True
            print("MANIOBRA PARA ALEJARSE DE LA PERSONA: {} ({})".format(maneuver["tipo"], escape_reason))
            if task is not None:
                emit("maniobra_de_escape", {"tarea_id": task["tarea_id"], "tipo": maneuver["tipo"], "detalle": escape_reason})
    if vigilance_action == "detener":
        manual_speed = 0.0
        manual_omega = 0.0
        if moving_task and not escape_ok:
            begin_person_wait(nearest)
        else:
            report_person_stop(nearest, False)
    elif vigilance.ocupada and moving_task and person_pause_until is None and not escape_ok:
        # Una orden nueva con alguien aun en la zona tambien espera (nunca arranca hacia la persona).
        zone = vigilance.en_zona(tracked)
        begin_person_wait(min(zone, key=lambda p: p["holgura"]) if zone else None)
    # Bandas de luz y pitido: amarillo con una persona cerca, parpadeo mientras le pide paso,
    # naranja si no se aparto, cian normal. Un pitido al entrar alguien a PERSONA_LENTO_M.
    near_now = any(p["holgura"] <= PERSONA_LENTO_M for p in tracked)
    if near_now and not person_near_announced:
        person_near_announced = True
        alerts.pitido()
    elif not any(p["holgura"] <= PERSONA_LENTO_M + 0.5 for p in tracked):
        person_near_announced = False
    if person_pause_until is not None:
        alerts.luz("persona" if int(robot.getTime() * 2) % 2 == 0 else "apagado")
    elif person_stuck:
        alerts.luz("detenido")
    elif near_now:
        alerts.luz("persona")
    else:
        alerts.luz("normal")

    # Ordenes del puente (agente / MCP). Se procesan aqui, en el hilo de Webots.
    if bridge is not None:
        for client, message in bridge.poll():
            handle_command(client, message)

    now = robot.getTime()
    target_speed = manual_speed if not navigation_active and maneuver is None else 0.0
    target_omega = manual_omega if not navigation_active and maneuver is None else 0.0

    # Orden ver_camara en curso (fotos para el agente). El barrido gira en el sitio (la seguridad final
    # sigue aplicando); la rafaga y la foto actual no mueven el robot.
    if camera_job is not None:
        forward = planar_forward(robot_node)
        camera_omega, camera_label = camera_job["trabajo"].paso(now, heading_delta(camera_job["frente_previo"], forward))
        camera_job["frente_previo"] = forward
        if camera_label:
            camera_job["fotos"].append(capture_photo(camera_label))
        if camera_job["trabajo"].mueve_el_robot and not navigation_active and maneuver is None:
            target_speed, target_omega = 0.0, camera_omega
        if camera_job["trabajo"].terminado:
            finish_camera_job()

    # Persona DELANTE y cerca. Con ruta planificada no se espera: la persona es una zona a
    # evitar, el planificador busca otra ruta y la seguridad solo frena el avance (puede girar).
    # Sin planificador (navegacion reactiva) se espera a que se aparte.
    if person_blocking and (mode not in (MODE_WAIT_PERSON, MODE_PLAN) or (wait_for_people and mode != MODE_WAIT_PERSON)):
        saved_mode = mode
        mode = MODE_WAIT_PERSON
        manual_speed = 0.0
        manual_omega = 0.0
        person_since = now
        person_warned = False
        blocker = min(people, key=lambda p: p["holgura"]) if people else {"holgura": 0.0, "angulo": 0.0}
        print("PERSONA DELANTE a {:.2f} m (angulo {:.0f}): ESPERANDO".format(blocker["holgura"], blocker["angulo"]))
        if task is not None:
            emit("persona_en_el_camino", {"tarea_id": task["tarea_id"], "holgura": round(blocker["holgura"], 2),
                                          "angulo": round(blocker["angulo"])})

    if mode == MODE_WAIT_PERSON:
        target_speed = 0.0
        target_omega = 0.0
        # No cuenta como falta de progreso ni consume el tiempo de una maniobra.
        progress_position = planar_position(robot_node)
        progress_time = now
        if maneuver is not None:
            maneuver["inicio"] += time_step / 1000.0
        if person_pause_until is not None:
            # Espera por personas: 1) "esperando" hasta que nadie queda a menos de PERSONA_LIBRE_M durante
            # PERSONA_LIBRE_S; 2) "escaneando" 180 grados; si aparece alguien a menos de PERSONA_LIBRE_M,
            # vuelve a 1). Al terminar el escaneo sin nadie, retoma. Tras PERSONA_ESPERA_S queda detenido.
            if now >= person_pause_until:
                person_stuck = True
                alerts.decir(FRASE_NO_PUEDO)
                if task is not None:
                    near = vigilance.cerca(tracked)
                    closest = min(near, key=lambda p: p["holgura"]) if near else None
                    finish_task("detenida", "persona_sigue_cerca", "Tras esperar {:.0f} s no se pudo confirmar la zona libre (nadie a menos de {:.1f} m y escaneo de 180 grados){}: el robot queda detenido".format(
                        task_options.get("espera_persona_s", PERSONA_ESPERA_S), PERSONA_LIBRE_M,
                        "; persona a {:.2f} m en ({:.2f}, {:.2f})".format(closest["holgura"], closest["x_mundo"], closest["y_mundo"]) if closest else ""))
                stop_navigation()
                maneuver = None
            elif person_phase == "escaneando":
                near = vigilance.cerca(tracked)
                if near:
                    closest = min(near, key=lambda p: p["holgura"])
                    vigilance.reactivar(now)
                    person_phase, person_scan = "esperando", None
                    detail = "Persona a {:.2f} m durante el escaneo (en ({:.2f}, {:.2f})): sigue esperando".format(
                        closest["holgura"], closest["x_mundo"], closest["y_mundo"])
                    print("ESCANEO INTERRUMPIDO: " + detail)
                    if task is not None:
                        emit("persona_durante_escaneo", {"tarea_id": task["tarea_id"], "holgura": round(closest["holgura"], 2),
                                                         "posicion": [round(closest["x_mundo"], 2), round(closest["y_mundo"], 2)], "detalle": detail})
                else:
                    forward = planar_forward(robot_node)
                    scan_index_before = person_scan.indice
                    scan_omega = person_scan.paso(heading_delta(person_scan_forward, forward))
                    person_scan_forward = forward
                    if person_scan.indice > scan_index_before:
                        # Fotos del escaneo de seguridad: el agente las pide con ver_camara(modo="barrido").
                        photo = capture_photo(camara_agente.BARRIDO_ETIQUETAS[min(scan_index_before, 2)])
                        if photo:
                            last_scan_photos.append(photo)
                    if scan_omega is None:
                        mode = saved_mode
                        end_person_wait()
                        print("ESCANEO DE 180 GRADOS SIN PERSONAS A MENOS DE {:.1f} m: REANUDANDO".format(PERSONA_LIBRE_M))
                        alerts.decir(FRASE_GRACIAS)
                        if task is not None:
                            emit("persona_se_aparto", {"tarea_id": task["tarea_id"], "espera_s": round(now - person_since, 1),
                                                       "detalle": "Nadie a menos de {:.1f} m y escaneo de 180 grados sin personas; el robot retoma la tarea.".format(PERSONA_LIBRE_M)})
                    else:
                        target_omega = scan_omega
            elif not vigilance.ocupada:
                person_phase = "escaneando"
                person_scan = personas.EscaneoPersonas(PERSONA_ESCANEO_GRADOS, PERSONA_ESCANEO_OMEGA)
                person_scan_forward = planar_forward(robot_node)
                person_scan_blocked_since = None
                last_scan_photos = []
                print("NADIE A MENOS DE {:.1f} m: ESCANEO DE 180 GRADOS ANTES DE SEGUIR".format(PERSONA_LIBRE_M))
                if task is not None:
                    emit("escaneo_personas", {"tarea_id": task["tarea_id"],
                                              "detalle": "Nadie a menos de {:.1f} m durante {:.0f} s; escaneo de 180 grados antes de seguir.".format(PERSONA_LIBRE_M, PERSONA_LIBRE_S)})
            elif now - person_last_request >= PERSONA_REPETIR_AVISO_S:
                person_last_request = now
                alerts.decir(FRASE_REPETIR)
        elif task is not None and not person_warned and person_since is not None and now - person_since > PERSONA_BLOQUEANDO_SEGUNDOS:
            person_warned = True
            emit("persona_bloqueando", {"tarea_id": task["tarea_id"], "segundos": round(now - person_since, 1),
                                        "detalle": "Una persona frena la tarea; el robot sigue esperando. Se puede esperar mas o cancelar."})
        if person_pause_until is None and not vigilance.ocupada and not person_blocking and person_clear_count >= PERSON_CLEAR_DETECTIONS:
            mode = saved_mode
            if mode in (MODE_AVOID_TURN, MODE_AVOID_FOLLOW):
                avoid_started = now
            print("PERSONA DESPEJADA: REANUDANDO")
            if task is not None:
                emit("persona_despejada", {"tarea_id": task["tarea_id"]})

    elif navigation_active and current_destination is not None:
        distance, goal_angle = goal_geometry(robot_node, current_destination)
        if lidar_ok:
            lidar_bad_since = None
        if distance <= ARRIVAL_DISTANCE:
            print("\nDESTINO ALCANZADO: {} | Distancia {:.2f} m".format(current_destination_name, distance))
            finish_task("exito", "llego", "Llego a {} (a {:.2f} m)".format(current_destination_name, distance))
            stop_navigation()
            target_speed = 0.0
            target_omega = 0.0
        elif not lidar_ok:
            target_speed = 0.0
            target_omega = 0.0
            if lidar_bad_since is None:
                lidar_bad_since = now
                emit("lidar_sin_datos", {"tarea_id": task["tarea_id"] if task else None, "lidar": {k: round(scan[k], 2) for k in ("left", "front_left", "front", "front_right", "right", "back")}})
            elif now - lidar_bad_since > LIDAR_SIN_DATOS_SEGUNDOS:
                finish_task("fallo", "lidar_sin_datos", "El LiDAR no da lecturas suficientes desde hace {:.0f} s; sin datos se considera bloqueado".format(now - lidar_bad_since))
                stop_navigation()
            if step_counter % LOG_EVERY_STEPS == 0:
                print("SEGURIDAD: LiDAR sin lecturas suficientes, STOP")
        elif mode == MODE_PLAN:
            target_speed, target_omega, plan_result = navigator.paso(robot_pose(robot_node), now)
            if plan_result == planificador.LLEGO:
                if distance <= PLAN_LLEGADA_CERCA:
                    print("\nDESTINO ALCANZADO (ruta): {} | Distancia {:.2f} m".format(current_destination_name, distance))
                    finish_task("exito", "llego", "Llego a {} por ruta planificada (a {:.2f} m)".format(current_destination_name, distance))
                else:
                    finish_task("fallo", "meta_inalcanzable", "La meta {} esta dentro de un obstaculo segun el mapa; el robot llego lo mas cerca posible (a {:.2f} m)".format(
                        current_destination_name, distance))
                stop_navigation()
                target_speed = target_omega = 0.0
            elif plan_result == planificador.SIN_RUTA:
                print("SIN RUTA A {}".format(current_destination_name))
                finish_task("fallo", "sin_ruta", "El mapa no tiene ningun camino libre hacia {} (distancia {:.2f} m): todo lo conocido alrededor esta bloqueado | {}".format(
                    current_destination_name, distance, scan_text(scan)))
                stop_navigation()
                target_speed = target_omega = 0.0
        elif mode == MODE_GOAL:
            # Girar hacia destino sin avanzar hasta que este orientado.
            if abs(goal_angle) > NAVIGATION_ANGLE_TOLERANCE:
                target_speed = 0.0
                target_omega = clamp(goal_angle * 1.2, -NAVIGATION_TURN_SPEED, NAVIGATION_TURN_SPEED)
            elif forward_corridor_clear(scan):
                target_speed = min(NAVIGATION_SPEED, max(0.06, 0.5 * distance))
                target_omega = clamp(goal_angle * 0.5, -NAVIGATION_TURN_SPEED, NAVIGATION_TURN_SPEED)
            else:
                # Obstruccion: la regla local elige el lado; la capa de seguridad sigue al final.
                target_speed = 0.0
                target_omega = 0.0
                direction = choose_avoid_direction(scan)
                if avoid_attempts >= MAX_AVOID_ATTEMPTS:
                    print("LIMITE DE EVASIONES: STOP")
                    finish_task("fallo", "limite_evasiones", "Obstaculo al frente tras {} evasiones; distancia al destino {:.2f} m | {}".format(avoid_attempts, distance, scan_text(scan)))
                    stop_navigation()
                elif direction is None:
                    print("NO HAY ESPACIO LATERAL SUFICIENTE: STOP")
                    finish_task("fallo", "sin_espacio_lateral", "Obstaculo al frente y ningun lado con espacio para girar | {}".format(scan_text(scan)))
                    stop_navigation()
                else:
                    avoid_direction = direction
                    avoid_attempts += 1
                    mode = MODE_AVOID_TURN
                    avoid_started = robot.getTime()
                    avoid_start_position = planar_position(robot_node)
                    print("OBSTACULO: GIRAR {} | {} | destino {}".format(avoid_direction, scan_text(scan), current_destination_name))
                    emit("evasion_iniciada", {"tarea_id": task["tarea_id"] if task else None, "direccion": avoid_direction,
                                              "intento": avoid_attempts, "max_intentos": MAX_AVOID_ATTEMPTS, "lidar": scan_text(scan)})
        elif mode == MODE_AVOID_TURN:
            target_speed = 0.0
            target_omega = AVOID_TURN_SPEED if avoid_direction == "LEFT" else -AVOID_TURN_SPEED
            # No depende de un numero de pasos: espera a ver espacio realmente libre.
            if forward_corridor_clear(scan) and front_distance >= FRONT_CLEAR_DISTANCE:
                mode = MODE_AVOID_FOLLOW
                target_omega = 0.0
                target_speed = AVOID_FORWARD_SPEED
                print("FRENTE LIBRE: SIGUIENDO BORDE DEL OBSTACULO")
        elif mode == MODE_AVOID_FOLLOW:
            # Velocidad y giro ajustados continuamente por distancia al obstaculo.
            if not forward_corridor_clear(scan):
                mode = MODE_AVOID_TURN
                target_speed = 0.0
                target_omega = AVOID_TURN_SPEED if avoid_direction == "LEFT" else -AVOID_TURN_SPEED
            else:
                target_speed = AVOID_FORWARD_SPEED
                target_omega = follow_side_omega(avoid_direction, left_distance, right_distance, goal_angle)
                traveled = float(np.linalg.norm(planar_position(robot_node) - avoid_start_position))
                if traveled >= AVOID_MIN_TRAVEL and abs(goal_angle) < AVOID_HEADING_TOLERANCE and forward_corridor_clear(scan) and front_distance > FRONT_CLEAR_DISTANCE:
                    mode = MODE_GOAL
                    print("EVASION TERMINADA: RETOMANDO {}".format(current_destination_name))
                    emit("evasion_terminada", {"tarea_id": task["tarea_id"] if task else None, "distancia_destino": round(distance, 2)})
        if navigation_active and mode in (MODE_AVOID_TURN, MODE_AVOID_FOLLOW) and robot.getTime() - avoid_started > AVOID_MAX_SECONDS:
            print("EVASION SIN SALIDA EN {:.0f} s: STOP".format(AVOID_MAX_SECONDS))
            finish_task("fallo", "evasion_sin_salida", "La evasion hacia {} no encontro salida en {:.0f} s | {}".format(avoid_direction, AVOID_MAX_SECONDS, scan_text(scan)))
            stop_navigation()
            target_speed = 0.0
            target_omega = 0.0
        # Vigilancia: navegando sin desplazarse = atascado (aunque ninguna regla haya saltado).
        if navigation_active:
            here = planar_position(robot_node)
            if float(np.linalg.norm(here - progress_position)) >= SIN_PROGRESO_DISTANCIA:
                progress_position = here
                progress_time = now
            elif now - progress_time > SIN_PROGRESO_SEGUNDOS:
                print("SIN PROGRESO EN {:.0f} s: STOP".format(SIN_PROGRESO_SEGUNDOS))
                finish_task("fallo", "sin_progreso", "Navegando sin avanzar {:.2f} m en {:.0f} s (modo {}); distancia al destino {:.2f} m | {}".format(
                    SIN_PROGRESO_DISTANCIA, SIN_PROGRESO_SEGUNDOS, mode, distance, scan_text(scan)))
                stop_navigation()
                target_speed = 0.0
                target_omega = 0.0
        if navigation_active and step_counter % LOG_EVERY_STEPS == 0:
            print("{} | {} | Dist {:.2f} m | Ang {:.2f} rad | {}".format(current_destination_name, mode, distance, goal_angle, scan_text(scan)))

    elif maneuver is not None:
        # Maniobra corta pedida por el agente (girar N grados / avanzar N metros).
        elapsed = now - maneuver["inicio"]
        if maneuver["tipo"] == "girar":
            forward = planar_forward(robot_node)
            maneuver["hecho"] += heading_delta(maneuver["frente_previo"], forward)
            maneuver["frente_previo"] = forward
            remaining = maneuver["objetivo"] - maneuver["hecho"]
            done = abs(remaining) < math.radians(2.0)
            target_omega = 0.0 if done else math.copysign(clamp(abs(remaining) * 1.5, 0.05, MANIOBRA_GIRO), remaining)
        else:
            maneuver["hecho"] = float(np.linalg.norm(planar_position(robot_node) - maneuver["posicion_inicial"]))
            remaining = abs(maneuver["objetivo"]) - maneuver["hecho"]
            done = remaining < 0.03
            target_speed = 0.0 if done else math.copysign(clamp(remaining * 0.8, 0.05, MANIOBRA_VELOCIDAD), maneuver["objetivo"])
        if done:
            amount = math.degrees(maneuver["hecho"]) if maneuver["tipo"] == "girar" else maneuver["hecho"]
            finish_task("exito", "maniobra_completa", "{} completado: {:.2f} {}".format(maneuver["tipo"], amount, "grados" if maneuver["tipo"] == "girar" else "m"))
            maneuver = None
            target_speed = 0.0
            target_omega = 0.0
        elif elapsed > MANIOBRA_TIEMPO_MAX:
            finish_task("fallo", "tiempo_agotado", "La maniobra {} no termino en {:.0f} s".format(maneuver["tipo"], MANIOBRA_TIEMPO_MAX))
            maneuver = None
            target_speed = 0.0
            target_omega = 0.0

    # SEGURIDAD FINAL: no permitir avance si la huella frontal esta ocupada.
    requested_speed, requested_omega = target_speed, target_omega
    safety_block = None
    if not lidar_ok:
        target_speed = 0.0
        target_omega = 0.0
        safety_block = "lidar_sin_datos"
    planned = navigation_active and mode == MODE_PLAN
    if target_speed > 0.0 and not (plan_forward_clear(scan) if planned else forward_corridor_clear(scan)):
        target_speed = 0.0
        if not planned:
            target_omega = 0.0  # en ruta planificada se puede seguir girando hacia la ruta
        safety_block = "corredor_frontal_ocupado"
        if planned:
            navigator.replanificar_ya()
        if step_counter % LOG_EVERY_STEPS == 0:
            print("SEGURIDAD CORREDOR: {} | STOP".format(scan_text(scan)))
    # Precaucion con rotaciones junto a maquinaria cercana. El escaneo por personas gira en el sitio
    # con los margenes de choque (como la ruta planificada).
    scanning = mode == MODE_WAIT_PERSON and person_phase == "escaneando"
    camera_turning = camera_job is not None and camera_job["trabajo"].mueve_el_robot and not navigation_active and maneuver is None
    if abs(target_omega) > 0.0 and target_speed == 0.0:
        turn_direction = "LEFT" if target_omega > 0 else "RIGHT"
        if not (plan_turn_clear(scan, turn_direction) if planned or scanning or camera_turning else turn_clearance(scan, turn_direction)):
            target_omega = 0.0
            safety_block = "sin_espacio_para_girar_" + ("izquierda" if turn_direction == "LEFT" else "derecha")
            if step_counter % LOG_EVERY_STEPS == 0:
                print("GIRO BLOQUEADO: {} | {}".format(turn_direction, scan_text(scan)))
    if target_speed < 0.0 and back_distance < SAFE_DISTANCE_BACK:
        target_speed = 0.0
        safety_block = "obstaculo_atras"
    if mode == MODE_WAIT_PERSON or person_blocking:
        if target_speed > 0.0:
            target_speed = 0.0
            safety_block = "persona_delante"
        if mode == MODE_WAIT_PERSON and not scanning:
            target_omega = 0.0
    elif person_near and target_speed > PERSONA_VELOCIDAD:
        target_speed = PERSONA_VELOCIDAD  # pasar con cuidado

    # Escaneo por personas que la seguridad no deja girar: no se pudo mirar alrededor, sigue esperando.
    if scanning and person_phase == "escaneando":
        if requested_omega != 0.0 and target_omega == 0.0:
            if person_scan_blocked_since is None:
                person_scan_blocked_since = now
            elif now - person_scan_blocked_since > PERSONA_ESCANEO_BLOQUEO_S:
                print("ESCANEO BLOQUEADO ({}): no se puede girar para mirar; sigue esperando".format(safety_block))
                if task is not None:
                    emit("escaneo_bloqueado", {"tarea_id": task["tarea_id"], "regla": safety_block,
                                               "detalle": "La seguridad impide girar para el escaneo de 180 grados; el robot sigue detenido y lo reintenta."})
                vigilance.reactivar(now)
                person_phase, person_scan, person_scan_blocked_since = "esperando", None, None
        else:
            person_scan_blocked_since = None

    # Navegacion frenada por la seguridad (por ejemplo, no puede girar hacia el destino):
    # se informa en segundos con la regla exacta, en vez de esperar al vigilante de progreso.
    if not navigation_active or mode == MODE_WAIT_PERSON or person_blocking:
        nav_blocked_since = None  # esperar a una persona no es un bloqueo
    else:
        nav_blocked = (requested_speed != 0.0 and target_speed == 0.0) or (requested_omega != 0.0 and target_omega == 0.0)
        if not nav_blocked:
            nav_blocked_since = None
        elif nav_blocked_since is None:
            nav_blocked_since = now
        elif now - nav_blocked_since > BLOQUEO_NAVEGACION_SEGUNDOS:
            print("NAVEGACION BLOQUEADA POR SEGURIDAD ({}): STOP".format(safety_block))
            finish_task("fallo", "bloqueado_por_seguridad", "La seguridad impide seguir hacia {} desde hace {:.0f} s ({}, modo {}) | {} | atras {:.2f}".format(
                current_destination_name, now - nav_blocked_since, safety_block, mode, scan_text(scan), back_distance))
            stop_navigation()
            target_speed = 0.0
            target_omega = 0.0

    # Una maniobra que la seguridad frena durante un rato falla con el motivo exacto.
    if maneuver is not None and mode != MODE_WAIT_PERSON:
        blocked = (requested_speed != 0.0 and target_speed == 0.0) or (requested_omega != 0.0 and target_omega == 0.0)
        if not blocked:
            maneuver["bloqueado_desde"] = None
        elif maneuver["bloqueado_desde"] is None:
            maneuver["bloqueado_desde"] = now
        elif now - maneuver["bloqueado_desde"] > MANIOBRA_BLOQUEO_SEGUNDOS:
            finish_task("fallo", "maniobra_bloqueada", "La seguridad impide {} ({}) | {} | atras {:.2f}".format(
                maneuver["tipo"], safety_block, scan_text(scan), back_distance))
            maneuver = None
            target_speed = 0.0
            target_omega = 0.0

    # TURN_SIGN corrige la direccion fisica de los motores si fuera necesario.
    target_omega *= TURN_SIGN
    left_speed = (target_speed - target_omega * DISTANCE_TO_CENTER) / WHEEL_RADIUS
    right_speed = (target_speed + target_omega * DISTANCE_TO_CENTER) / WHEEL_RADIUS
    motor_left_wheel.setVelocity(left_speed)
    motor_right_wheel.setVelocity(right_speed)

motor_left_wheel.setVelocity(0.0)
motor_right_wheel.setVelocity(0.0)
if bridge is not None:
    bridge.cerrar()
cv2.destroyAllWindows()
