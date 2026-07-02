import torch
import torch.nn as nn


class StockLSTM(nn.Module):
 
    def __init__(self, input_size=1, hidden_size=64, num_layers=2,
                 output_size=5, dropout=0.2):

        super(StockLSTM, self).__init__()

        self.hidden_size = hidden_size
        self.num_layers  = num_layers

        # The core LSTM layer — processes the 60-day sequence
        self.lstm = nn.LSTM(
            input_size  = input_size,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout if num_layers > 1 else 0,
        )

        # Dropout applied after the LSTM, before the final linear layer
        self.dropout = nn.Dropout(dropout)

        # Final layer: maps the LSTM's hidden state to 5 output values
        # (one predicted price per future day)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        """
        x shape: (batch_size, sequence_length=60, input_size=1)
        returns: (batch_size, output_size=5)
        """
        # Initialise hidden state and cell state with zeros
        batch_size = x.size(0)
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(x.device)

        # Run the sequence through the LSTM
        # lstm_out shape: (batch_size, sequence_length, hidden_size)
        lstm_out, _ = self.lstm(x, (h0, c0))

        # We only care about the LAST time step's output —
        # it has "seen" the entire 60-day sequence
        last_step = lstm_out[:, -1, :]   # shape: (batch_size, hidden_size)

        # Apply dropout for regularisation
        last_step = self.dropout(last_step)

        # Map to 5 predicted future prices
        predictions = self.fc(last_step)  # shape: (batch_size, 5)

        return predictions


if __name__ == "__main__":
    # Quick sanity check — does the model run end to end?
    model = StockLSTM(input_size=1, hidden_size=64, num_layers=2, output_size=5)

    # Fake batch: 8 samples, 60 days each, 1 feature
    dummy_input = torch.randn(8, 60, 1)
    output = model(dummy_input)

    print(f"Input shape : {dummy_input.shape}")
    print(f"Output shape: {output.shape}")   # should be (8, 5)
    print("Model architecture test passed.")
