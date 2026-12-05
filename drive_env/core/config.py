# | Configuration information shared by Gym interface and Browser simulation

# | Task interface config (NOTE: DO NOT CHANGE TO ENSURE TRAINED POLICIES COMPATIBILITY)
FPS = 30                    # Frames per second
TILE_SIZE_M = 1.3          # Tile-size in meters

# | Map generation config (NOTE: DO NOT CHANGE TO ENSURE TRAINED POLICIES COMPATIBILITY)
LANECOUNT = 4
BOUNDRY_WIDTH = 2
VISIBILITY_HEIGHT = int((LANECOUNT + (2 * BOUNDRY_WIDTH)) * 1.4)   # Height (number of rows) of the visible region
MAX_SPEED = 30   # Maximum allowed speed of ego car (meters per second)

# | Rendering config (NOTE: DO NOT CHANGE TO ENSURE TRAINED POLICIES COMPATIBILITY)
FORWARD_RATIO = 0.90    # What percentage of the visible window will be ahead of ego/static ego position


# | Context feature constants (shared by mapgenerator and MDP)
CONTEXT_DURATION = 25  # Maximum number of rows for which the context will remain active
CONTEXT_DELAY = 20      # Rows from a sign to what it announces (its hazard, rail line or
                       #  intersection; a landslide lies landslide_buffer rows further). The MDP
                       #  pins a sign until the car is this many rows past it.
CONTEXT_FREQ = 9    # Upper bound on contextual factors per section; MapGenerator lowers it to
                    #  section_length // (1.1 * (CONTEXT_DURATION + context_gap)) when sections are
                    #  too short


# | Human-task Config (minimum map duration (s) = (SECTION_LENGTH * SECTION_COUNT * TILE_SIZE_M) / MAX_SPEED)
SECTION_LENGTH = 200 # Number of rows
SECTION_COUNT = 5 # Number of sections


# | Map seeds (can be used when running experiments)
MAP_SEEDS = [283, 394, 762, 581, 659, 264, 67, 138]
