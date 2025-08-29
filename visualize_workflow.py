import pandas as pd
import matplotlib.pyplot as plt

def plot_cost_landscape(csv_path='tfim_phase_sweep.csv'):
    df = pd.read_csv(csv_path)
    plt.figure()
    plt.plot(df['h'], df['cost'], marker='o')
    plt.xlabel('Transverse field h')
    plt.ylabel('Optimized cost')
    plt.title('QuEEP Cost Landscape')
    plt.grid(True)
    plt.show()

def plot_witness_metrics(csv_path='tfim_phase_sweep.csv'):
    df = pd.read_csv(csv_path)
    plt.figure()
    plt.plot(df['h'], df['gate_count'], label='Gate Count')
    plt.plot(df['h'], df['depth'], label='Circuit Depth')
    plt.xlabel('Transverse field h')
    plt.ylabel('Metric')
    plt.title('Witness Metrics')
    plt.legend()
    plt.grid(True)
    plt.show()

def main():
    plot_cost_landscape()
    plot_witness_metrics()

if __name__ == '__main__':
    main()
