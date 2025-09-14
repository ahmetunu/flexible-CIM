import math
import csv
import numpy as np


# Recursively flatten a dictionary
def flatten_dict(d, parent_key="", sep="_"):
    items = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


def read_weight(filename: str) -> list[list]:
    with open(filename, "r") as f:
        data = [line.strip() for line in f if line.strip()]
    # Convert to a list of lists of bits (0/1)
    return [[int(bit) for bit in b] for b in data]


def validate_weights(weights, row_count, col_count, weight_row_count, weight_col_count, precision, verbose) -> None:
    bit_count = 0
    # Check if there are enough bits and calculate the number of elements in the weights array
    for row in weights:
        if len(row) < precision:
            print(f"Weight {row} does not have enough bits. Found {len(row)}, expected {precision}.")
            exit(1)
        bit_count += len(row)
    # Calculate the required number of weights
    required_elements = math.floor((row_count * col_count) / (weight_row_count * weight_col_count)) * precision
    # Check if there are enough weights in the array
    if bit_count >= required_elements:
        if verbose:
            print(f"Weight file has enough bits. Found {bit_count}, "
                  f"required {required_elements}.")
    else:
        print(f"Weight file does not have enough bits. Found {bit_count}, "
              f"required {required_elements}.")
        exit(1)


def read_inputs(filename: str) -> list[list]:
    with open(filename, "r") as f:
        data = [line.strip() for line in f if line.strip()]
    # Convert to a list of lists of bits (0/1)
    return [[int(bit) for bit in b] for b in data]


def validate_inputs(inputs, row_count, weight_row_count, precision, verbose) -> None:
    bit_count = 0
    # Check if there are enough bits and calculate the number of elements in the inputs array
    for row in inputs:
        if len(row) < precision:
            print(f"Input {row} does not have enough bits. Found {len(row)}, expected {precision}.")
            exit(1)
        bit_count += len(row)
    # Calculate the required number of inputs
    required_elements = math.floor(row_count / weight_row_count) * precision
    # Check if there are enough weights in the array
    if bit_count >= required_elements:
        if verbose:
            print(f"Input file has enough bits. Found {bit_count}, "
                  f"required {required_elements}.")
    else:
        print(f"Input file does not have enough bits. Found {bit_count}, "
              f"required {required_elements}.")
        exit(1)


def organize_weights(weights, row_count, col_count,
                     weight_row_count, weight_col_count, precision, verbose) -> list[list]:
    # init the CIM array and fill with "U"s
    array = [["U" for _ in range(col_count)] for _ in range(row_count)]
    # write the weights into the array
    # start from row 0, col 0
    col = 0
    row = 0
    # read the weights and write into the CIM array
    for i in range(len(weights)):  # rows
        # If array has enough rows, continue. Else, goto row zero.
        if row_count - row < weight_row_count:
            row = 0
            col += weight_col_count
        # If array has enough cols, continue.
        if col_count - col < weight_col_count:
            break
        # Fill the array
        for j in range(precision):  # columns
            r = row + (precision - 1 - j) % weight_row_count
            c = col + math.floor((precision - 1 - j) / weight_row_count)
            array[r][c] = weights[i][precision - 1 - j]
        row += weight_row_count
    # Write the array into a file
    if verbose:
        with open("report_weights.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerows(array)
        print(f"Weights are organized for the CIM array and saved in 'report_weights.csv'.")
    # return the weights
    return array


def calculate(weights, n, inputs, m, k, row_count, col_count,
              weight_row_count, weight_col_count, verbose) -> list[float]:
    # "U"s in the inputs array must be replaced with "0"s for np operations
    inputs = [[0 if val == "U" else val for val in row] for row in inputs]
    # Calculate the required number of inputs
    input_count = math.floor(row_count / weight_row_count)
    # Convert binary inputs (input_count of them) to decimal
    # Only take the first M bits of each row (list of binaries)
    inputs_decimal = [int("".join(map(str, row[:m])), 2) for row in inputs[:input_count]]

    # Calculate the number of sums
    sum_count = math.floor(col_count / weight_col_count)
    # Read the corresponding weights and convert to decimal
    weights_decimal = [int("".join(map(str, row[:n])), 2) for row in weights[:input_count * sum_count]]
    cim_array_decimal = np.array(weights_decimal).reshape(sum_count, input_count).T

    # Do the MAC operation
    mac = np.round(np.dot(cim_array_decimal.T, np.array(inputs_decimal)).T
                   / 2 ** (n + m - k) / row_count).astype(int)
    # Write the MAC result in a file
    if verbose:
        with open("report_mac_calculated.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(mac)
        print(f"Calculated MAC results (decimal) are saved in 'report_mac_calculated.csv'.")

    return mac


class Capacitor:

    def __init__(self, c: float = 0, q: float = 0, m: float = 1):
        self.c = c  # [F]
        self.q = q  # [Coulomb]
        self.m = m  # Multiplier and 0 < m <= 1

    def get_v(self) -> float:
        return self.get_q() / self.get_c()

    def get_q(self) -> float:
        return self.q * self.m

    def set_q(self, q: float):
        self.q = q / self.m

    def get_c(self) -> float:
        return self.c * self.m

    def get_area_coef(self) -> float:
        return self.c

    def set_c(self, c: float):
        self.c = c / self.m

    def get_m(self) -> float:
        return self.m

    def set_m(self, m: float):
        self.m = max(min(m, 1), 0)


class Switch:

    def __init__(self, s: bool, cn):
        self.s = s  # State of the switch, open
        self.cn: CapNetwork = cn

    def close(self) -> None:
        if not self.s:
            self.s = True
            self.cn.redistribute()
            self.action()

    def open(self) -> None:
        if self.s:
            self.s = False
            self.action()

    def action(self) -> None:
        pass


class Switch0(Switch):
    # Number of times, the switch is opened/closed
    ActivityCounter: int = 0
    # Used for delay calculations
    DelayCounterOpening: int = 0
    DelayCounterClosing: int = 0

    def action(self) -> None:
        Switch0.ActivityCounter += 1


class Switch1(Switch):
    # Number of times, the switch is opened/closed
    ActivityCounter: int = 0
    # Used for delay calculations
    DelayCounterOpening: int = 0
    DelayCounterClosing: int = 0

    def action(self) -> None:
        Switch1.ActivityCounter += 1


class Switch2(Switch):
    # Number of times, the switch is opened/closed
    ActivityCounter: int = 0
    # Used for delay calculations
    DelayCounterOpening: int = 0
    DelayCounterClosing: int = 0

    def action(self) -> None:
        Switch2.ActivityCounter += 1


class Switch3(Switch):
    # Number of times, the switch is opened/closed
    ActivityCounter: int = 0
    # Used for delay calculations
    DelayCounterOpening: int = 0
    DelayCounterClosing: int = 0

    def action(self) -> None:
        Switch3.ActivityCounter += 1


class CapNetwork:

    def __init__(self, c1: float = 225e-15, c2: float = 225e-15):
        # Caps
        self.c1: Capacitor = Capacitor(c1, 0)
        self.c2: Capacitor = Capacitor(c2, 0)
        # Bit-Line Cap. This will be set by the bit-line.
        self.c0: Capacitor = Capacitor(0, 0)
        # Switches
        self.s0: Switch0 = Switch0(False, self)  # Connects to bit-line
        self.s1: Switch1 = Switch1(False, self)  # Connects C1 and C2
        self.s2: Switch2 = Switch2(False, self)  # Grounds C2
        self.s3: Switch3 = Switch3(False, self)  # Connects C1 to the next network
        # Connected networks
        self.previous = None
        self.next = None

    def caps_c1_and_connected_ones(self, caps: list) -> None:
        # C1 is always connected, add it
        caps.append(self.c1)
        # If bit-line switch is closed add the bit-line cap
        if self.s0.s:
            caps.append(self.c0)
        # If C2 is connected, add it
        if self.s1.s:
            caps.append(self.c2)

    # All connected caps on the right of this network
    def caps_next_connected(self, caps: list) -> None:
        if self.s3.s:
            if self.next is not None:
                self.next.caps_c1_and_connected_ones(caps)
                self.next.caps_next_connected(caps)

    # All connected caps on the left of this network
    def caps_previous_connected(self, caps: list) -> None:
        if self.previous is not None:
            if self.previous.s3.s:
                self.previous.caps_c1_and_connected_ones(caps)
                self.previous.caps_previous_connected(caps)

    # Get a list of all connected caps
    def get_all_connected_caps(self) -> list[Capacitor]:
        # An empty list to store the connected caps
        caps: list = []
        # Get all connected caps
        self.caps_c1_and_connected_ones(caps)
        self.caps_previous_connected(caps)
        self.caps_next_connected(caps)
        return caps

    def ground_c0(self) -> None:
        # Set the charge
        self.c0.set_q(0)
        # If S0 switch closed, ground all connected caps
        if self.s0.s:
            # Ground all connected caps
            caps: list[Capacitor] = self.get_all_connected_caps()
            for cap in caps:
                cap.set_q(0)

    def charge_c0(self, q: float = 0) -> None:
        # Set the charge
        self.c0.set_q(self.c0.get_q() + q)
        # If S0 switch closed, redistribute charge
        if self.s0.s:
            self.redistribute()

    # Adds charge q to C1 and redistributes the total charge
    # If charge is injected via the cells, the switch S0 must be closed.
    def redistribute(self, q: float = 0) -> None:
        # Check if C2 grounded
        if self.s2.s:
            self.c2.set_q(0)
            # Check if C1 grounded
            if self.s1.s:
                self.c1.set_q(0)
                # Ground all connected caps
                caps: list[Capacitor] = self.get_all_connected_caps()
                for cap in caps:
                    cap.set_q(0)
                # Nothing to do
                return
        # If C1 not grounded, redistribute the charge
        caps: list = self.get_all_connected_caps()
        # Calculate the total charge and capacitance. Caps are parallel.
        total_c = sum(c.get_c() for c in caps)
        total_q = sum(c.get_q() for c in caps) + q
        # Calculate the resulting potential
        result_v = total_q / total_c
        # Update the charges
        for cap in caps:
            cap.set_q(cap.get_c() * result_v)


class BitLine:
    # Capacitance of the bit-line
    C: float = 0.0001e-15  # 0.2e-15  # [F] / row
    # Number of charge injections, all bit-lines
    Counter: int = 0

    def __init__(self, cn: CapNetwork, row_count: float):
        # The cap network, bit-line cap will be taken into account in this network
        self.CN: CapNetwork = cn
        # Set the bit-line cap
        self.CN.c0.set_c(self.C * row_count)

    def inject_charge(self, q: float) -> None:
        # Check if network connected
        if self.CN is not None:
            # Charge the bit-line
            self.CN.charge_c0(q)
            # Increment the counter
            self.Counter += 1

    def pre_discharge(self) -> None:
        # Ground the capacitor
        self.CN.ground_c0()


def set_cell_q(q: float):
    Cell.Q = q


class Cell:
    # Amount of charge removed by a 8T RAM cell. 35 ps RWL pulse, average read current 2.5 uA.
    Q: float = 10e-6 * 35e-12  # [Coulomb]
    VDD: float = 0.8  # [V]
    Energy: float = 0.0  # [J]

    def __init__(self, bl: BitLine, dummy: bool = False, s: bool = False):
        # State of the cell
        self.s = s
        # Connected bit-line
        self.bl = bl
        # Is used for padding
        self.dummy = dummy

    # Applies a pulse to the RWL
    def read(self, pulse_width: float) -> None:
        # Check if pulse_width is practical
        if pulse_width < 35e-12:
            print(f"Pulse width {pulse_width} s is too small.")
            exit(1)
        # If a 1 is stored, charge (discharge) the bit-line
        if self.s:
            # Correction due to rise and fall times of the RWL [10.1109/JSSC.2020.3031290]
            q = (1 + (pulse_width - 35e-12) * 0.03 * 1e12) * self.Q
            self.bl.inject_charge(q)
            # Register energy needed to be supplied by the pre-charge transistors
            Cell.Energy += q * self.VDD

    def set_state(self, s: bool) -> None:
        self.s = s

    def get_state(self) -> bool:
        if not self.dummy:
            return self.s
        else:
            return False

    def set_dummy(self, dummy: bool) -> None:
        self.dummy = dummy


class WordLine:
    # Number of times word-lines activated
    ActivationCounter: int = 0
    # Delay due to word-line
    Delay: float = 0.0
    # Number of activation in the critical path
    CriticalCounter: int = 0

    def __init__(self, dummy: bool = False):
        self.cells: list[Cell] = []
        self.dummy = dummy

    def add_cell(self, cell: Cell) -> None:
        self.cells.append(cell)

    def drive(self, pulse_width: float):
        if not self.dummy:
            WordLine.ActivationCounter += 1
            for cell in self.cells:
                cell.read(pulse_width)

    def set_dummy(self, dummy: bool) -> None:
        self.dummy = dummy


class CellArray:

    def __init__(self, row_count: int, col_count: int):
        self.cells: list[list[Cell]] = []
        self.row_count = row_count
        self.col_count = col_count

    def add_cells(self, cells: list[list[Cell]]) -> None:
        # Check the number of columns in each row
        for row in cells:
            if len(row) != self.col_count:
                print(f"Row does not have enough cells. Found {len(row)}, expected {self.col_count}.")
                exit(1)
            self.cells.append(row)
        # Check the number of rows
        if len(cells) != self.row_count:
            print(f"Number of rows is not correct. Found {len(cells)}, expected {self.row_count}.")
            exit(1)


class ADC:
    Counter: int = 0

    def __init__(self, col_count: int, max_v: float, precision: int, cns: list[CapNetwork]):
        self.col_count: int = col_count
        self.max_v = max_v
        self.precision = precision
        self.cns: list[CapNetwork] = cns

    def convert(self, indexes: list[int]) -> list[int]:
        # Check indexes
        for i in indexes:
            if i not in range(self.col_count):
                print(f"Column index {i} is out of range.")
            # Record ADC operation
            self.Counter += 1
        # The conversion results
        return [max(min(round(self.cns[i].c1.get_v() / self.max_v * 2 ** self.precision),
                        2 ** self.precision - 1), 0) for i in indexes]


def register_switching(switch: str, state: bool) -> None:
    if switch == "s0" or switch == "S0":
        if state:
            Switch0.DelayCounterClosing += 1
        else:
            Switch0.DelayCounterOpening += 1
    elif switch == "s1" or switch == "S1":
        if state:
            Switch1.DelayCounterClosing += 1
        else:
            Switch1.DelayCounterOpening += 1
    elif switch == "s2" or switch == "S2":
        if state:
            Switch2.DelayCounterClosing += 1
        else:
            Switch2.DelayCounterOpening += 1
    elif switch == "s3" or switch == "S3":
        if state:
            Switch3.DelayCounterClosing += 1
        else:
            Switch3.DelayCounterOpening += 1
    else:
        print(f"Invalid switch state. Found {switch}, expected s0, s1, s2 or s3.")
        exit(1)


class Memory:

    def __init__(self, row_count: int, col_count: int, adc_count: int, adc_max_v: float, adc_precision: int,
                 adc_speed: float, c1: list[float], c2: list[float], verbose: bool = False) -> None:
        # Reset the counters
        self.reset()
        # Load memory properties
        self.row_count = row_count
        self.col_count = col_count
        # The cell array
        self.cell_array: CellArray = CellArray(row_count, col_count)
        # The word-lines
        self.word_lines: list[WordLine] = [WordLine() for _ in range(row_count)]
        # The capacitor networks
        self.cap_networks: list[CapNetwork] = [CapNetwork(c1[i], c2[i]) for i in range(col_count)]
        # Connect successive cap networks
        for i in range(col_count - 1):
            self.cap_networks[i].next = self.cap_networks[i + 1]
        for i in range(col_count - 1):
            self.cap_networks[i + 1].previous = self.cap_networks[i]
        # The bit-lines
        self.bit_lines: list[BitLine] = [BitLine(self.cap_networks[i], row_count) for i in range(col_count)]
        # Instantiate the cells
        cells = [[Cell(self.bit_lines[i]) for i in range(col_count)] for _ in range(row_count)]
        # Assign the array to the cell array
        self.cell_array.add_cells(cells)
        # Link rows with word-lines
        for i in range(row_count):
            row = cells[i]
            for j in range(col_count):
                self.word_lines[i].add_cell(row[j])
        # Define the ADCs
        self.adc_count = adc_count
        self.adc_precision = adc_precision
        self.adc: ADC = ADC(col_count, adc_max_v, adc_precision, self.cap_networks)
        # Counter for bit-line pre-charge
        self.pre_discharge_counter = 0
        # Set how fast is ADC compared to memory
        self.adc_speed = adc_speed
        # Reporting
        self.verbose = verbose

    def set_weights(self, weights: list[list]) -> None:
        # Check the number of columns in each row
        for row in weights:
            if len(row) != self.col_count:
                print(f"Row does not have enough cells. Found {len(row)}, expected {self.col_count}.")
                exit(1)
        # Check the number of rows
        if len(weights) != self.row_count:
            print(f"Number of rows is not correct. Found {len(weights)}, expected {self.row_count}.")
            exit(1)
        for i in range(self.row_count):
            row = self.cell_array.cells[i]
            for j in range(self.col_count):
                if weights[i][j] == 0:
                    row[j].set_state(False)
                elif weights[i][j] == 1:
                    row[j].set_state(True)
                elif weights[i][j] == "U":
                    row[j].set_dummy(True)
                else:
                    print(f"Invalid cell state. Found {weights[i][j]}, expected 0 or 1.")
                    exit(1)

    # Get the potential on the c1 capacitors
    def report_c1_potentials(self) -> list[float]:
        v_on_c1s = [round(cn.c1.get_v() * 1000) / 1000 for cn in self.cap_networks]
        if self.verbose:
            with open("report_potential_on_c1.csv", "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(v_on_c1s)
            print(f"Potentials on the C1 caps are saved in 'report_potential_on_c1.csv'.")
        return v_on_c1s

    def drive(self, pulse_width: float, inputs: list) -> None:
        # Check the length of the inputs
        if len(inputs) > self.row_count:
            inputs = inputs[:self.row_count]
            print(f"There are more inputs than required. The extra ones have been removed!")
        elif len(inputs) < self.row_count:
            inputs += ["U"] * (self.row_count - len(inputs))
            print(f"Number of inputs is less than the number of rows.")
        # Drive the word-lines
        for i in range(self.row_count):
            if inputs[i] == 0:
                pass
            elif inputs[i] == 1:
                self.word_lines[i].drive(pulse_width)
            elif inputs[i] == "U":
                self.word_lines[i].set_dummy(True)
            else:
                print(f"Invalid input state. Found {inputs[i]}, expected 0 or 1.")
                exit(1)
        # Add a wod-line drive operation into critical path
        WordLine.Delay += pulse_width
        WordLine.CriticalCounter += 1

    # Sets the states of the switches
    def set_switch_state(self, switches: list[str], states: list[bool]) -> None:
        if len(states) == 1:
            states = [states[0] for _ in range(self.col_count)]
        # Check the length of the states list
        elif len(states) != self.col_count:
            print(f"Number of states is not correct. Found {len(states)}, expected {self.col_count}.")
            exit(1)
        # Set the switches
        for switch in switches:
            for i in range(self.col_count):
                if switch == "s0" or switch == "S0":
                    if states[i]:
                        self.cap_networks[i].s0.close()
                    else:
                        self.cap_networks[i].s0.open()
                elif switch == "s1" or switch == "S1":
                    if states[i]:
                        self.cap_networks[i].s1.close()
                    else:
                        self.cap_networks[i].s1.open()
                elif switch == "s2" or switch == "S2":
                    if states[i]:
                        self.cap_networks[i].s2.close()
                    else:
                        self.cap_networks[i].s2.open()
                elif switch == "s3" or switch == "S3":
                    if states[i]:
                        self.cap_networks[i].s3.close()
                    else:
                        self.cap_networks[i].s3.open()
                else:
                    print(f"Invalid switch state. Found {switch}, expected s0, s1, s2 or s3.")
                    exit(1)

    # Adds switch operation to critical path

    # Discharge the bit-lines
    def pre_discharge(self):
        self.pre_discharge_counter += 1
        for bl in self.bit_lines:
            bl.pre_discharge()

    def convert(self, indexes: list[int], shift: int = 0) -> list[int]:
        adc_results = self.adc.convert(indexes)
        adc_results = [n * 2**shift for n in adc_results]
        if self.verbose:
            with open("report_mac_simulated.csv", "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(adc_results)
            print(f"ADC results are saved in 'report_mac_simulated.csv'.")
        return adc_results

    def report_energy(self) -> dict:
        print("Energy")
        print("---------------------------------------------------------")
        print(f"Number of bit-line pre-charges: {self.col_count * self.pre_discharge_counter}")
        print(f"Energy required for pre-charging: {round(Cell.Energy * 1e13) / 1e1} pJ.")
        print(f"Number of word-line pulses: {WordLine.ActivationCounter}")
        print(f"Number of switch SB activities (on + off): {Switch0.ActivityCounter}")
        print(f"Number of switch SC activities (on + off): {Switch1.ActivityCounter}")
        print(f"Number of switch SZ activities (on + off): {Switch2.ActivityCounter}")
        print(f"Number of switch SN activities (on + off): {Switch3.ActivityCounter}")
        print(f"Number of ADC ({self.adc_precision}-bit) operations: {self.adc.Counter}")
        return {"num_pre_charge": self.col_count * self.pre_discharge_counter,
                "energy_pre_charge_pj": round(Cell.Energy * 1e13) / 1e1,
                "num_word_line_pulses": WordLine.ActivationCounter,
                "num_sB_activity": Switch0.ActivityCounter,
                "num_sC_activity": Switch1.ActivityCounter,
                "num_sZ_activity": Switch2.ActivityCounter,
                "num_sN_activity": Switch3.ActivityCounter,
                "num_adc_operations": self.adc.Counter}

    def report_latency(self) -> dict:
        print("Latency")
        print("---------------------------------------------------------")
        print(f"Time required for bit-line pre-charges/discharge: {self.pre_discharge_counter} x T_pre_charge")
        print(f"Word-line pulse width: 100 ps")
        print(f"Time required for word-line pulses: {round(WordLine.Delay * 1e12)} ps")
        print(f"Time required for bit-line to settle: {WordLine.CriticalCounter} x T_bit_line_settle")
        print(f"Time required for switch SB to open: {Switch0.DelayCounterOpening} x T_SO_1_to_0")
        print(f"Time required for switch SB to close: {Switch0.DelayCounterClosing} x T_SO_0_to_1")
        print(f"Time required for switch SC to open: {Switch1.DelayCounterOpening} x T_S1_1_to_0")
        print(f"Time required for switch SC to close: {Switch1.DelayCounterClosing} x T_S1_0_to_1")
        print(f"Time required for charge sharing between c1 and c2: "
              f"{Switch1.DelayCounterClosing} x T_c1_c2_charge_sharing")
        print(f"Time required for switch SZ to open: {Switch2.DelayCounterOpening} x T_S2_1_to_0")
        print(f"Time required for switch SZ to close: {Switch2.DelayCounterClosing} x T_S2_0_to_1")
        print(f"Time required for discharging c2: {Switch2.DelayCounterClosing} x T_c2_discharge")
        print(f"Time required for switch SN to open: {Switch3.DelayCounterOpening} x T_S3_1_to_0")
        print(f"Time required for switch SN to close: {Switch3.DelayCounterClosing} x T_S3_0_to_1")
        print(f"Time required for charge sharing between neighbouring c1 caps: "
              f"{Switch3.DelayCounterClosing} x T_c1_c1_charge_sharing")
        print(f"Time required for ADC operations: {math.ceil(self.adc.Counter / self.adc_count)} x "
              f"ADC ({self.adc_precision}-bit) delay")
        return {"num_pre_charge": self.pre_discharge_counter,
                "time_word_line_pulses_ps": round(WordLine.Delay * 1e12),
                "num_bit_line_convergence_waits": WordLine.CriticalCounter,
                "num_sB_open": Switch0.DelayCounterOpening,
                "num_sB_close": Switch0.DelayCounterClosing,
                "num_sC_open": Switch1.DelayCounterOpening,
                "num_sC_close": Switch1.DelayCounterClosing,
                "num_sZ_open": Switch2.DelayCounterOpening,
                "num_sZ_close": Switch2.DelayCounterClosing,
                "num_sN_open": Switch3.DelayCounterOpening,
                "num_sN_close": Switch3.DelayCounterClosing,
                "num_c1_c2_charge_sharing_wait": Switch1.DelayCounterClosing,
                "num_c2_discharge_wait": Switch2.DelayCounterClosing,
                "num_c1_c1_charge_sharing_wait": Switch3.DelayCounterClosing,
                "num_adc_delay": math.ceil(self.adc.Counter / self.adc_count)}

    def report_area(self) -> dict:
        print("Area")
        print("---------------------------------------------------------")
        print(f"Area required for memory array: {self.row_count * self.col_count} x cell area")
        print(f"Area required for switch SB: {self.col_count} x Switch SB area")
        print(f"Area required for switch SC: {self.col_count} x Switch SC area")
        print(f"Area required for switch SZ: {self.col_count} x Switch SZ area")
        print(f"Area required for switch SN: {self.col_count} x Switch SN area")
        print(f"Area required for caps c1 and c2: "
              f"{round(sum([cn.c1.get_area_coef() + cn.c2.get_area_coef() for cn in self.cap_networks]) * 1e12)} x A.")
        print(f"Area required for ADCs: {self.adc_count} x ADC ({self.adc_precision}-bit) area")
        return {"num_memory_cell": self.row_count * self.col_count,
                "num_sB": self.col_count, "num_sC": self.col_count,
                "num_sZ": self.col_count, "num_sN": self.col_count,
                "area_of_c1_and_c2_proportional_to":
                    round(sum([cn.c1.get_area_coef() + cn.c2.get_area_coef() for cn in self.cap_networks]) * 1e12),
                "num_adc": self.adc_count}

    def report_memory_utilization(self) -> dict:
        print("Memory array utilization")
        print("------------------------------------------------------------")
        cell_count = self.row_count * self.col_count
        print(f"Number of memory cells: {cell_count}")
        utilized = sum([0 if wl.dummy else 0 if c.dummy else 1 for wl in self.word_lines for c in wl.cells])
        print(f"Number of used cells: "f"{utilized}")
        print(f"Memory space utilization: "f"{round(utilized / cell_count * 100) / 100}")
        # Circuit latency could be due to ADC latency, or it could be due to memory latency
        # Calculate the normalized latency of the circuit for pipelined case.
        cycle_time_pipelined = max(math.ceil(self.adc.Counter / self.adc_count) / self.adc_speed, 1)
        print(f"Memory time utilization w/ pipelining: {round(1 / cycle_time_pipelined * 100) / 100}")
        # Calculate the normalized latency of the circuit for pipelined case.
        cycle_time_not_pipelined = 1 + math.ceil(self.adc.Counter / self.adc_count) / self.adc_speed
        print(f"Memory time utilization w/o pipelining: {round(1 / cycle_time_not_pipelined * 100) / 100}")
        # Overall memory latency
        print(f"Overall memory utilization w/ pipelining: "
              f"{round(utilized / cell_count / cycle_time_pipelined * 100) / 100}")
        print(f"Overall memory utilization w/o pipelining: "
              f"{round(utilized / cell_count / cycle_time_not_pipelined * 100) / 100}")
        return {"num_memory_cells": cell_count,
                "num_used_cells": utilized,
                "memory_space_utilization": round(utilized / cell_count * 100) / 100,
                "normalized_cycle_time_w_pipeline": cycle_time_pipelined,
                "normalized_cycle_time_wo_pipeline": cycle_time_not_pipelined,
                "memory_time_utilization_w_pipeline": round(1 / cycle_time_pipelined * 100) / 100,
                "memory_time_utilization_wo_pipeline": round(1 / cycle_time_not_pipelined * 100) / 100,
                "overall_memory_utilization": round(utilized / cell_count / cycle_time_not_pipelined * 100) / 100}

    def report_adc_utilization(self) -> dict:
        print("ADC utilization")
        print("------------------------------------------------------------")
        print(f"Number of required ADC operations: {self.adc.Counter}")
        print(f"Number of ADCs: {self.adc_count}")
        print(f"ADC speed: {self.adc_speed} x memory speed")
        print(f"Effective number of ADCs per memory operation: {self.adc_speed * self.adc_count}")
        # Ideally calculate the normalized latency due to ADCs.
        # ADC operates during this time, and it is idl during the remaining time.
        adc_busy_ideal = self.adc.Counter / self.adc_count / self.adc_speed
        # Circuit latency could be due to ADC latency, or it could be due to memory latency
        # Calculate the normalized latency of the circuit for pipelined case.
        cycle_time_pipelined = max(math.ceil(self.adc.Counter / self.adc_count) / self.adc_speed, 1)
        print(f"ADC utilization w/ pipelining: {round(adc_busy_ideal / cycle_time_pipelined * 100) / 100}")
        # Calculate the normalized latency of the circuit for pipelined case.
        cycle_time_not_pipelined = 1 + math.ceil(self.adc.Counter / self.adc_count) / self.adc_speed
        print(f"ADC utilization w/o pipelining: {round(adc_busy_ideal / cycle_time_not_pipelined * 100) / 100}")
        return {"num_adc_operations": self.adc.Counter,
                "num_adc": self.adc_count,
                "adc_speed": self.adc_speed,
                "effective_num_adc_operations": self.adc_speed * self.adc_count,
                "normalized_ideal_adc_busy_time": adc_busy_ideal,
                "normalized_cycle_time_w_pipeline": cycle_time_pipelined,
                "normalized_cycle_time_wo_pipeline": cycle_time_not_pipelined,
                "adc_utilization_w_pipeline": round(adc_busy_ideal / cycle_time_pipelined * 100) / 100,
                "adc_utilization_wo_pipeline": round(adc_busy_ideal / cycle_time_not_pipelined * 100) / 100}

    def report(self) -> dict:
        print()
        energy = self.report_energy()
        print()
        latency = self.report_latency()
        print()
        area = self.report_area()
        print()
        memory_utilization = self.report_memory_utilization()
        print()
        adc_utilization = self.report_adc_utilization()
        return {"row_count": self.row_count, "col_count": self.col_count, "adc_count": self.adc_count,
                "energy": energy, "latency": latency, "area": area, "memory_utilization": memory_utilization,
                "adc_utilization": adc_utilization}

    def reset(self):
        Switch0.ActivityCounter = 0
        Switch0.DelayCounterOpening = 0
        Switch0.DelayCounterClosing = 0
        Switch1.ActivityCounter = 0
        Switch1.DelayCounterOpening = 0
        Switch1.DelayCounterClosing = 0
        Switch2.ActivityCounter = 0
        Switch2.DelayCounterOpening = 0
        Switch2.DelayCounterClosing = 0
        Switch3.ActivityCounter = 0
        Switch3.DelayCounterOpening = 0
        Switch3.DelayCounterClosing = 0
        BitLine.Counter = 0
        Cell.Energy = 0
        WordLine.ActivationCounter = 0
        WordLine.Delay = 0
        WordLine.CriticalCounter = 0
        ADC.Counter = 0
