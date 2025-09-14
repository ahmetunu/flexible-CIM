import os

from cim_library import *
from datetime import datetime

# Enable/disable reporting
verbose: bool = True
# Delete the report logs
if os.path.exists("./report.csv"):
    os.remove("./report.csv")
# Delete the log of potentials
if os.path.exists("./report_potential_on_c1.csv"):
    os.remove("./report_potential_on_c1.csv")

# Size of the CIM array
row_count: int = 256
col_count: int = 64

# Number of ADCs
for adc_count in [8]:  # [4, 8, 16]:
    # ADC speed, normalized to memory speed
    for adc_speed in [1]:  # [1, 2, 4, 8]:
        # Report
        if verbose:
            print(f"Row count: {row_count}, column count: {col_count}, ADC count: {adc_count}, "
                  f"ADS speed: {adc_speed} x memory speed")

        # N: Weight precision, fixed N = 8
        # M: Input precision, fixed N = 8
        # K: Output precision, fixed N = 8
        for N, M, K in [(8, 8, 8)]:
            # Number of products in the sum of the mac
            for row_utilization in [1]:  # [1, 1 / 2, 1 / 4, 1 / 8]:
                R = int(row_count * row_utilization)
                # Report
                if verbose:
                    print(f"Weight precision: {N}-bits, input precision: {M}, "
                          f"output precision: {K}, number of products in a sum: {R}")

                # Weight organization
                weight_row_count: int = 1
                weight_col_count: int = math.ceil(N / weight_row_count)
                if verbose:
                    print(f"Weights are organized as {weight_row_count} x {weight_col_count}.")

                # Read the weights and store bits into a list
                weights_array = read_weight("weights.txt")
                # Check if there are enough weights
                validate_weights(weights_array, row_count, col_count,
                                 weight_row_count, weight_col_count, N, verbose)

                # Read the inputs and store bits into a list
                inputs_array = read_inputs("inputs.txt")
                # Get first R rows of the input array and fill remaining rows with "U"s
                inputs_array = inputs_array[:R] + [["U"] * M] * (row_count - R)
                # Check if there are enough inputs
                validate_inputs(inputs_array, row_count, weight_row_count, M, verbose)

                # Organize the weights for the cim array
                cim_array = organize_weights(weights_array, row_count, col_count,
                                             weight_row_count, weight_col_count, N, verbose)
                # MAC the inputs and weights and calculate the expected outputs,
                # calculated by vector matrix multiplication of np
                calculate(weights_array, N, inputs_array, M, K,
                          row_count, col_count, weight_row_count, weight_col_count, verbose)


                def sinangil_2020() -> dict:
                    # Define the CIM Macro. adc_max_v corresponds to 2^K
                    # adc_max_v depends on the width of pulses applied to the word-lines,
                    # calibrated for 100 ps pulses
                    cim_macro = Memory(row_count, col_count, adc_count, 0.2, K, adc_speed,
                                       [52.5 * 6400e-15, 52.5 * 3200e-15, 52.5 * 1600e-15, 52.5 * 0800e-15,
                                        52.5 * 0400e-15, 52.5 * 0200e-15, 52.5 * 0100e-15, 52.5 * 0050e-15] * int(col_count / N),
                                       [52.5 * 0050e-15, 52.5 * 3250e-15, 52.5 * 4850e-15, 52.5 * 5650e-15,
                                        52.5 * 6050e-15, 52.5 * 6250e-15, 52.5 * 6350e-15, 52.5 * 6400e-15] * int(col_count / N),
                                       verbose)
                    # Initialize the cells of the macro with data read from the file
                    cim_macro.set_weights(cim_array)

                    # ----------
                    # Controller
                    # ----------
                    # Close s0 and s1 switches, connect c1 and c2 caps to the bit-lines
                    cim_macro.set_switch_state(["s0", "s1"], [True])
                    # This is in the critical path
                    register_switching("s0", True)
                    # Pre-discharge (pre-charge) the bit-lines
                    cim_macro.pre_discharge()
                    # Save the potentials on the C1 caps
                    cim_macro.report_c1_potentials()

                    binary_list = [row[:M] for row in inputs_array[:row_count]]
                    binary_list = [row[:M] if row[:M] != ["U"] * M else [0] * M for row in binary_list]
                    unused_list = [1 if row[:M] == ["U" * M] else 0 for row in inputs_array[:row_count]]
                    decimal_list = [int("".join(map(str, bits)), 2) for bits in binary_list]
                    binary_list = [[1] * int(num) + [0] * int(2 ** M - num - 1) for num in decimal_list]
                    binary_list = [["U" * int(2 ** M - 1)] if unused_list[i] else binary_list[i]
                                   for i in range(len(binary_list))]

                    # Feed the inputs into the memory
                    for i in range(2 ** M - 1):
                        cim_macro.drive(100e-12, [row[M - 1 - i] for row in binary_list])

                    # Save the potentials on the C1 caps
                    cim_macro.report_c1_potentials()

                    # Open s0 switches, disconnect the capacitor c1 from the bit-lines, also disconnect c2
                    cim_macro.set_switch_state(["s0", "s1"], [False])
                    register_switching("s0", False)
                    # Close s3 switches, connect the N neighbouring c1 capacitors. Charge sharing.
                    cim_macro.set_switch_state(["s3"], ([True] * (N - 1) + [False]) * int(col_count / N))
                    register_switching("s3", True)
                    # Open s3 switches, disconnect the c1 capacitors.
                    cim_macro.set_switch_state(["s3"], [False])
                    register_switching("s3", False)

                    # Save the potentials on the C1 caps
                    cim_macro.report_c1_potentials()

                    # Run the ADCs, only sample the c1s below MSB bit-lines
                    cim_macro.convert(list(range(0, col_count, N)))

                    # -----------------
                    # End of controller
                    # -----------------

                    # Report energy, latency, area, utilization
                    print("")
                    print("---------------------------------------------------------")
                    print("Simulation report for sinangil_2020")
                    print("---------------------------------------------------------")
                    print("")
                    report = cim_macro.report()
                    print("")
                    print("---------------------------------------------------------")
                    print("End of report for sinangil_2020")
                    print("---------------------------------------------------------")
                    print("")

                    return report


                # Simulate CIM macro
                sim_report = sinangil_2020()

                set_up = {"macro": "sinangil_2020_v1_256", "date-time": "'" + str(datetime.now()) + "'",
                          "weight_precision": N, "input_precision": M, "number_of_input_rows": R,
                          "weight_row_count": weight_row_count, "weight_col_count": weight_col_count}

                sim_result = {"set_up": set_up, "report": sim_report}

                sim_results_flat = flatten_dict(sim_result)

                write_header = False if os.path.exists("./report.csv") else True

                with open("report.csv", "w" if write_header else "a", newline="") as f:
                    writer = csv.writer(f)
                    # Write header
                    if write_header:
                        writer.writerow(sim_results_flat.keys())
                    # Write data row
                    writer.writerow(sim_results_flat.values())

with open("report.csv", "r") as f:
    content = f.read()

content = content.replace(",", ";")
content = content.replace(".", ",")

with open("report_.csv", "w") as f:
    f.write(content)
