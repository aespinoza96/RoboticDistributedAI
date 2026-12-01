# Webots R2025a: controlador DEL PROPIO Pedestrian (DEF PERSONA_MOVIL): hace una ronda por la fabrica,
# como un operario: su sitio -> ENTREGA_1 -> ENTREGA_2 -> ENTREGA_3 -> su sitio, quedandose 30 s en
# cada entrega (PAUSA_ENTREGA_S), por los pasillos y rodeando las cintas y mesas (no en linea recta), en curva en las esquinas.
# No modifica cajas, maquinaria, entregas ni el controlador del MiR100.
# Lo usa el mundo mir100_solo_pedestrian.wbt: Pedestrian { controller "obstaculos_moviles" controllerArgs ["--animado"] }.
# controllerArgs NO puede quedar vacio: sin argumentos el PROTO Pedestrian se construye rigido (sin
# articulaciones) y no hay piernas que mover. El Pedestrian ya es supervisor (puede leer al MiR100).
#
# Animacion: el ciclo de paso (angulos de brazos, piernas, pies y cabeza y el balanceo de altura) es el
# del controlador "pedestrian" de Webots (Cyberbotics, Apache 2.0). Aqui avanza con la DISTANCIA
# caminada, no con el tiempo: si el peaton se detiene junto al MiR100, deja de mover las piernas y
# vuelve poco a poco a la postura de pie. Ademas gira hacia donde camina, en curva al andar y en el sitio
# si tiene que dar casi la vuelta.
# Si el MiR100 le cierra el paso, primero le cede el paso: se aparta a un refugio a un lado del pasillo
# (REFUGIOS, a mas de 3.5 m del robot) y espera a que pase. Si vuelve a toparse con el camino de la misma
# parada, salta esa entrega y se va a la siguiente por el camino que no pasa junto al robot.
from controller import Supervisor
import math
import time

SPEED = 0.50                 # m/s del peaton (paso tranquilo)
TURN_SPEED = 1.6             # rad/s maximos al cambiar de direccion (con 0.5 m/s, curvas de ~0.3 m de radio)
TURN_IN_PLACE = 1.2          # rad: mas desviado que esto, gira en el sitio antes de andar
ARRIVAL = 0.08               # m: punto de paso alcanzado
MIN_DISTANCE_TO_MIR = 1.25   # el peaton se detiene si al avanzar quedaria a menos de esto del MiR100
STAND_BLEND_SECONDS = 0.6    # tiempo para pasar de la marcha a la postura de pie al detenerse
TURN_BACK_SECONDS = 2.0      # parado por el MiR100 este tiempo = cambia de plan (si no, ambos se esperan)
# Refugios: zonas libres a un lado de los pasillos (comprobadas con las posiciones del mundo). El MiR100 solo
# reanuda sin nadie a menos de 3 m, asi que el refugio debe quedar a mas de 3.5 m de el; y luego deja pasar.
REFUGIOS = [(-7.0, 2.6), (-7.0, -1.2), (-2.5, -5.0), (-5.5, -4.8)]
REFUGIO_DIST_ROBOT = 3.5     # m minimos entre el refugio y el robot
REFUGIO_MAX_PASEO = 9.0      # m maximos hasta el refugio
SALE_REFUGIO_DIST = 4.0      # sale cuando el robot esta a mas de esto...
SALE_REFUGIO_S = 3.0         # ...durante este tiempo seguido,
REFUGIO_MAX_S = 45.0         # o como mucho tras este tiempo simulado en el refugio
ROBOT_DEF = 'MIR100'
PAUSA_ENTREGA_S = 30.0     # se queda trabajando en cada entrega antes de ir a la siguiente (antes 5 s)
# La pausa se mide en tiempo de RELOJ, no de simulacion: con YOLO la simulacion suele ir mas lenta que el
# tiempo real (x0.5 = 60 s simulados duran 2 min), y lo que se quiere ver es que se mueva cada 60 s.

# ===== RONDA =====
# (x, y, pausa_s, nombre). Si el nombre es un DEF del mundo (ENTREGA_n), se usa su posicion real.
# Los puntos intermedios salen de las posiciones de las cintas, mesas y armarios del mundo, comprobados
# con un margen de 0.4 m: la cinta elevada (x 1.77, y -1.45..6.55) parte la fabrica, asi que para ir de
# ENTREGA_2 a ENTREGA_3 hay que rodearla por el sur; al este se pasa por x 8.2 (la cinta de y -1.05
# acaba en x 7.18) y al oeste por x -4.0 (la cinta de y 0.69 empieza en x -3.0). Unos 63 m por vuelta.
ROUTE = [
    (-2.51, -5.18, 4.0, 'su sitio'),
    (-2.60, -3.00, 0.0, ''),
    (3.33, -3.78, PAUSA_ENTREGA_S, 'ENTREGA_1'),
    (6.00, -2.50, 0.0, ''),
    (8.20, -2.50, 0.0, ''),
    (8.20, 2.80, 0.0, ''),
    (3.76, 4.31, PAUSA_ENTREGA_S, 'ENTREGA_2'),
    (8.20, 2.80, 0.0, ''),
    (8.20, -2.50, 0.0, ''),
    (6.00, -2.50, 0.0, ''),
    (-4.00, -2.50, 0.0, ''),
    (-4.00, 3.60, 0.0, ''),
    (-3.61, 4.31, PAUSA_ENTREGA_S, 'ENTREGA_3'),
    (-4.00, 3.60, 0.0, ''),
    (-4.00, -2.50, 0.0, ''),
    (-2.60, -3.00, 0.0, ''),
]

# ===== CICLO DE PASO (controlador pedestrian de Webots) =====
JOINT_NAMES = [
    'leftArmAngle', 'leftLowerArmAngle', 'leftHandAngle',
    'rightArmAngle', 'rightLowerArmAngle', 'rightHandAngle',
    'leftLegAngle', 'leftLowerLegAngle', 'leftFootAngle',
    'rightLegAngle', 'rightLowerLegAngle', 'rightFootAngle',
    'headAngle',
]
WALK_ANGLES = [
    [-0.52, -0.15, 0.58, 0.7, 0.52, 0.17, -0.36, -0.74],  # brazo izquierdo
    [0.0, -0.16, -0.7, -0.38, -0.47, -0.3, -0.58, -0.21],  # antebrazo izquierdo
    [0.12, 0.0, 0.12, 0.2, 0.0, -0.17, -0.25, 0.0],  # mano izquierda
    [0.52, 0.17, -0.36, -0.74, -0.52, -0.15, 0.58, 0.7],  # brazo derecho
    [-0.47, -0.3, -0.58, -0.21, 0.0, -0.16, -0.7, -0.38],  # antebrazo derecho
    [0.0, -0.17, -0.25, 0.0, 0.12, 0.0, 0.12, 0.2],  # mano derecha
    [-0.55, -0.85, -1.14, -0.7, -0.56, 0.12, 0.24, 0.4],  # pierna izquierda
    [1.4, 1.58, 1.71, 0.49, 0.84, 0.0, 0.14, 0.26],  # rodilla izquierda
    [0.07, 0.07, -0.07, -0.36, 0.0, 0.0, 0.32, -0.07],  # pie izquierdo
    [-0.56, 0.12, 0.24, 0.4, -0.55, -0.85, -1.14, -0.7],  # pierna derecha
    [0.84, 0.0, 0.14, 0.26, 1.4, 1.58, 1.71, 0.49],  # rodilla derecha
    [0.0, 0.0, 0.42, -0.07, 0.07, 0.07, -0.07, -0.36],  # pie derecho
    [0.18, 0.09, 0.0, 0.09, 0.18, 0.09, 0.0, 0.09],  # cabeza
]
HEIGHT_OFFSETS = [-0.02, 0.04, 0.08, -0.03, -0.02, 0.04, 0.08, -0.03]
WALK_SEQUENCES = len(HEIGHT_OFFSETS)
CYCLE_TO_DISTANCE_RATIO = 0.22   # metros caminados por cada fase del ciclo


def walk_pose(walked):
    """Angulos de las articulaciones y desplazamiento de altura tras caminar 'walked' metros."""
    phase = walked / CYCLE_TO_DISTANCE_RATIO
    sequence = int(phase) % WALK_SEQUENCES
    following = (sequence + 1) % WALK_SEQUENCES
    ratio = phase - int(phase)
    angles = [row[sequence] * (1.0 - ratio) + row[following] * ratio for row in WALK_ANGLES]
    height = HEIGHT_OFFSETS[sequence] * (1.0 - ratio) + HEIGHT_OFFSETS[following] * ratio
    return angles, height


def turn_towards(current, target, max_step):
    error = math.atan2(math.sin(target - current), math.cos(target - current))
    return current + max(-max_step, min(max_step, error))


def siguiente_por_bloqueo(route, next_point, px, py, rx, ry):
    """El MiR100 (rx, ry) bloquea el camino hacia la proxima parada con nombre: devuelve
    (indice del punto de paso al que ir, parada saltada, parada nueva) o None si no hay salida.
    Elige, entre los puntos de paso de la ronda que llevan a la parada siguiente, el mas cercano
    que no quede del lado del robot (asi no vuelve a toparse con el)."""
    n = len(route)
    target = next_point
    for _ in range(n):
        if route[target][3]:
            break
        target = (target + 1) % n
    nueva = (target + 1) % n
    for _ in range(n):
        if route[nueva][3]:
            break
        nueva = (nueva + 1) % n
    mejor = None
    k = (target + 1) % n
    while True:
        vx, vy = route[k][0] - px, route[k][1] - py
        if vx * (rx - px) + vy * (ry - py) <= 0.0:          # no va hacia el robot
            d = math.hypot(vx, vy)
            if mejor is None or d < mejor[0]:
                mejor = (d, k)
        if k == nueva:
            break
        k = (k + 1) % n
    return None if mejor is None else (mejor[1], route[target][3], route[nueva][3])


def elegir_refugio(px, py, rx, ry):
    """Refugio al que apartarse para dejar pasar al robot (rx, ry): a mas de REFUGIO_DIST_ROBOT de el,
    alcanzable sin ir hacia el robot y el mas cercano al peaton; None si no hay ninguno."""
    mejor = None
    for (fx, fy) in REFUGIOS:
        vx, vy = fx - px, fy - py
        d = math.hypot(vx, vy)
        if d > REFUGIO_MAX_PASEO or math.hypot(fx - rx, fy - ry) < REFUGIO_DIST_ROBOT:
            continue
        if vx * (rx - px) + vy * (ry - py) > 0.0:                 # habria que acercarse al robot
            continue
        if mejor is None or d < mejor[0]:
            mejor = (d, (fx, fy))
    return None if mejor is None else mejor[1]


supervisor = Supervisor()
time_step = int(supervisor.getBasicTimeStep())
dt = time_step / 1000.0
person = supervisor.getSelf()
robot = supervisor.getFromDef(ROBOT_DEF)

if robot is None:
    # Sin el robot el peaton no puede respetar la distancia y lo atravesaria (se mueve por teletransporte).
    raise RuntimeError('No se encontro DEF {} en el mundo: el peaton no puede guardar distancia.'.format(ROBOT_DEF))

translation = person.getField('translation')
rotation = person.getField('rotation')
joints = [person.getField(name) for name in JOINT_NAMES]
if translation is None or rotation is None or any(field is None for field in joints):
    raise RuntimeError('Este controlador debe ser el del Pedestrian, con controllerArgs no vacio (si no, no tiene articulaciones).')

# Entregas en su posicion real del mundo (por si se mueven en el editor).
for index, (wx, wy, pause, name) in enumerate(ROUTE):
    node = supervisor.getFromDef(name) if name.startswith('ENTREGA_') else None
    if node is not None:
        position = node.getPosition()
        ROUTE[index] = (position[0], position[1], pause, name)

x, y, base_z = translation.getSFVec3f()
next_point = 1
pause_until = None
direction = 1       # +1 recorre ROUTE hacia adelante, -1 hacia atras (tras dar media vuelta)
blocked_since = None
refugio = None      # (x, y) mientras se aparta para dejar pasar al MiR100
refugio_desde = None
robot_lejos_desde = None
cedio_en = None     # indice de ROUTE hacia el que iba cuando cedio el paso (la segunda vez, salta)
walked = 0.0        # metros caminados: hacen avanzar el ciclo de paso
stand_blend = 0.0   # 0 = postura de marcha, 1 = de pie (detenido)
yaw = math.atan2(ROUTE[next_point][1] - y, ROUTE[next_point][0] - x)
announced = None
print('PEDESTRIAN MOVIL ACTIVO (con animacion de marcha) | El resto de objetos permanece inmovil')

while supervisor.step(time_step) != -1:
    now = supervisor.getTime()
    robot_pos = robot.getPosition()
    if refugio is not None:
        tx, ty, pause, name = refugio[0], refugio[1], 0.0, ''
    else:
        tx, ty, pause, name = ROUTE[next_point]
    dx, dy = tx - x, ty - y
    distance = math.hypot(dx, dy)
    step = 0.0
    turning = False
    if pause_until is not None and time.monotonic() < pause_until:
        pass                                                   # trabajando en una entrega (reloj real)
    elif refugio is not None and distance < ARRIVAL:
        # En el refugio: espera a que el robot pase y quede lejos.
        refugio_desde = now if refugio_desde is None else refugio_desde
        if math.hypot(robot_pos[0] - x, robot_pos[1] - y) > SALE_REFUGIO_DIST:
            robot_lejos_desde = now if robot_lejos_desde is None else robot_lejos_desde
        else:
            robot_lejos_desde = None
        if (robot_lejos_desde is not None and now - robot_lejos_desde >= SALE_REFUGIO_S) or \
                now - refugio_desde >= REFUGIO_MAX_S:
            print('PEDESTRIAN: sale del refugio y sigue su ronda')
            refugio, refugio_desde, robot_lejos_desde = None, None, None
    elif distance < ARRIVAL:
        pause_until = time.monotonic() + pause if pause > 0.0 else None
        if name and announced != next_point:
            announced = next_point
            print('PEDESTRIAN: llega a {} (t simulado {:.0f} s); sigue en {:.0f} s de reloj'.format(name, now, pause))
        next_point = (next_point + direction) % len(ROUTE)
    else:
        pause_until = None
        heading = math.atan2(dy, dx)
        yaw = turn_towards(yaw, heading, TURN_SPEED * dt)
        error = abs(math.atan2(math.sin(heading - yaw), math.cos(heading - yaw)))
        if error > TURN_IN_PLACE:
            turning = True                                     # casi de espaldas: gira en el sitio
        else:
            # Anda mientras gira (curva); mas despacio cuanto mas desviado. Cerca del punto va directo.
            step = min(SPEED * dt * max(0.2, math.cos(error)), distance)
            ux, uy = (dx / distance, dy / distance) if distance < 0.4 else (math.cos(yaw), math.sin(yaw))
            nx, ny = x + ux * step, y + uy * step
            if math.hypot(nx - robot_pos[0], ny - robot_pos[1]) < MIN_DISTANCE_TO_MIR:
                step = 0.0
                if blocked_since is None:
                    blocked_since = now
                elif now - blocked_since >= TURN_BACK_SECONDS:
                    # El MiR100 tambien espera a que la persona se aleje. Primero cederle el paso
                    # apartandose a un refugio; si ya cedio en este tramo, saltar a la siguiente entrega.
                    lugar = elegir_refugio(x, y, robot_pos[0], robot_pos[1]) if cedio_en != next_point else None
                    salto = None if lugar is not None else \
                        siguiente_por_bloqueo(ROUTE, next_point, x, y, robot_pos[0], robot_pos[1])
                    if lugar is not None:
                        refugio, refugio_desde, robot_lejos_desde, cedio_en = lugar, None, None, next_point
                        print('PEDESTRIAN: cede el paso al MiR100, se aparta a ({:.1f}, {:.1f})'.format(*lugar))
                    elif salto is not None:
                        next_point, saltada, nueva = salto
                        direction = 1
                        print('PEDESTRIAN: el MiR100 bloquea el paso a {}, va a {}'.format(saltada, nueva))
                    else:
                        next_point = (next_point - direction) % len(ROUTE)
                        direction = -direction
                        print('PEDESTRIAN: el MiR100 bloquea el paso, da media vuelta')
                    blocked_since = None
            else:
                blocked_since = None
                x, y = nx, ny

    if step > 0.0:
        walked += step
        stand_blend = max(0.0, stand_blend - dt / STAND_BLEND_SECONDS)
    elif turning:
        walked += 0.25 * SPEED * dt                                       # dando la vuelta: pasos cortos
        stand_blend = max(0.0, stand_blend - dt / STAND_BLEND_SECONDS)
    else:
        stand_blend = min(1.0, stand_blend + dt / STAND_BLEND_SECONDS)   # detenido: ponerse de pie

    angles, height = walk_pose(walked)
    for field, angle in zip(joints, angles):
        field.setSFFloat(angle * (1.0 - stand_blend))
    translation.setSFVec3f([x, y, base_z + height * (1.0 - stand_blend)])
    rotation.setSFRotation([0.0, 0.0, 1.0, yaw])
