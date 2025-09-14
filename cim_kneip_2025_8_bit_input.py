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

        # N: Weight precision [4, 8]
        # M: Input precision [4, 8]
        # K: Output precision [4, 8]
        for N, M, K in [(8, 8, 8)]:  # [(8, 8, 8), (7, 7, 7), (6, 6, 6), (5, 5, 5), (4, 4, 4)]:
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


                def kneip_2025() -> dict:
                    # Define the CIM Macro. adc_max_v corresponds to 2^K
                    # adc_max_v depends on the width of pulses applied to the word-lines,
                    # calibrated for 100 ps pulses
                    cim_macro = Memory(row_count, col_count, adc_count, 0.2, K, adc_speed,
                                       [1320e-15 for _ in range(col_count)],
                                       [1320e-15 for _ in range(col_count)], verbose)
                    # Initialize the cells of the macro with data read from the file
                    cim_macro.set_weights(cim_array)

                    # ----------
                    # Controller
                    # ----------
                    # Close s0 switches, connect c1 caps to the bit-lines
                    cim_macro.set_switch_state(["s0"], [True])
                    # This is in the critical path
                    register_switching("s0", True)
                    # Pre-discharge (pre-charge) the bit-lines
                    cim_macro.pre_discharge()
                    # Save the potentials on the C1 caps
                    cim_macro.report_c1_potentials()

                    # Feed the inputs into the memory
                    for i in range(M):
                        cim_macro.drive(100e-12, [row[M - 1 - i]
                                                  for row in inputs_array[:row_count]])
                        # Open s0 switches, disconnect the capacitor c1 from the bit-lines
                        cim_macro.set_switch_state(["s0"], [False])
                        register_switching("s0", False)
                        # Close s1 switches, connect the c1 and c2 capacitors. Charge sharing.
                        cim_macro.set_switch_state(["s1"], [True])
                        register_switching("s1", True)
                        # Open s1 switches, disconnect the c1 and c2 capacitors.
                        cim_macro.set_switch_state(["s1"], [False])
                        register_switching("s1", False)
                        # If all bits are processed, do not connect c1 to bit-lines.
                        # Before the loop a pre_discharge is performed.
                        if i < M - 1:
                            # Close s0 switches, connect the capacitor c1 to the bit-lines
                            cim_macro.set_switch_state(["s0"], [True])
                            register_switching("s0", True)
                            # Save the potentials on the C1 caps
                            cim_macro.report_c1_potentials()
                            # Pre-discharge (pre-charge) the bit-lines
                            cim_macro.pre_discharge()

                    # Close s2 switches, discharge c2
                    cim_macro.set_switch_state(["s2"], [True])
                    register_switching("s2", True)
                    # Open s2
                    cim_macro.set_switch_state(["s2"], [False])
                    register_switching("s2", False)
                    # Number of weights in a row
                    nwr = math.floor(col_count / N)
                    # Halve the charge on c1 for LSBs via closing corresponding s1 switches
                    cim_macro.set_switch_state(["s1"],
                                               ([False] * (N - 1) + [True]) * nwr
                                               + [False] * (col_count - nwr * N))
                    register_switching("s1", True)
                    # Open s1 switches, disconnect c1 from c2
                    cim_macro.set_switch_state(["s1"], [False])
                    register_switching("s1", False)
                    # Save the potentials on the C1 caps
                    cim_macro.report_c1_potentials()

                    # Close s3 switches sequentially, from LSB to MSB
                    for i in range(N - 1):
                        # Close corresponding s3 switches
                        cim_macro.set_switch_state(["s3"],
                                                   ([False] * (N - 2 - i) + [True]
                                                    + [False] * (i + 1)) * nwr
                                                   + [False] * (col_count - nwr * N))
                        register_switching("s3", True)
                        # Open s3 switches, disconnect c1 from c2
                        cim_macro.set_switch_state(["s3"], [False])
                        register_switching("s3", False)
                        # Save the potentials on the C1 caps
                        cim_macro.report_c1_potentials()

                    # Run the ADCs, only sample the c1s below MSB bit-lines
                    cim_macro.convert(list(range(0, nwr * N, N)))
                    # -----------------
                    # End of controller
                    # -----------------

                    # Report energy, latency, area, utilization
                    print("")
                    print("---------------------------------------------------------")
                    print("Simulation report for kneip_2025")
                    print("---------------------------------------------------------")
                    print("")
                    report = cim_macro.report()
                    print("")
                    print("---------------------------------------------------------")
                    print("End of report for kneip_2025")
                    print("---------------------------------------------------------")
                    print("")

                    return report


                # Simulate CIM macro
                sim_report = kneip_2025()

                set_up = {"macro": "kneip_2025_v1_256", "date-time": "'" + str(datetime.now()) + "'",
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
