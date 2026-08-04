foc = 500.0        # Camera focal length in centimeters
real_hight_bicycle = 26.04      # Reference bicycle height in inches
real_hight_car = 59.08      # Reference passenger-car height in inches
real_hight_motorcycle = 47.24      # Reference motorcycle height in inches
real_hight_bus = 125.98      # Reference bus height in inches
real_hight_truck = 137.79   # Reference truck height in inches

# Monocular distance-estimation helpers
def detect_distance_car(h):
    dis_inch = (real_hight_car * foc) / (h - 2)
    dis_cm = dis_inch * 2.54
    dis_cm = int(dis_cm)
    dis_m = dis_cm/100
    return dis_m

def detect_distance_bicycle(h):
    dis_inch = (real_hight_bicycle * foc) / (h - 2)
    dis_cm = dis_inch * 2.54
    dis_cm = int(dis_cm)
    dis_m = dis_cm / 100
    return dis_m

def detect_distance_motorcycle(h):
    dis_inch = (real_hight_motorcycle * foc) / (h - 2)
    dis_cm = dis_inch * 2.54
    dis_cm = int(dis_cm)
    dis_m = dis_cm/100
    return dis_m

def detect_distance_bus(h):
    dis_inch = (real_hight_bus * foc) / (h - 2)
    dis_cm = dis_inch * 2.54
    dis_cm = int(dis_cm)
    dis_m = dis_cm/100
    return dis_m

def detect_distance_truck(h):
    dis_inch = (real_hight_truck * foc) / (h - 2)
    dis_cm = dis_inch * 2.54
    dis_cm = int(dis_cm)
    dis_m = dis_cm/100
    return dis_m
