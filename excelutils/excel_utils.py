from openpyxl import load_workbook
from openpyxl.styles import Alignment


class excelUtils:
    @staticmethod
    def read_from_excel(file_path, sheet_name=None):
        """Read an Excel sheet and return a list of dicts, one per row.

        The first row is the header (e.g. question, actual_output).
        Values are stripped of extra spaces and blank rows are skipped.
        Each dict also carries 'row_num' (the Excel row) so results can be written back.
        """
        workbook = load_workbook(file_path, data_only=True)
        sheet = workbook[sheet_name] if sheet_name else workbook.active

        rows = sheet.iter_rows(values_only=True)
        headers = [str(h).strip() for h in next(rows)]

        data = []
        for row_num, row in enumerate(rows, start=2):
            if all(cell is None or str(cell).strip() == "" for cell in row):
                continue
            record = {h: str(v).strip() if v is not None else "" for h, v in zip(headers, row)}
            record["row_num"] = row_num
            data.append(record)
        return data

    @staticmethod
    def write_to_excel(file_path, results, sheet_name=None):
        """Write result columns back into the same sheet.

        results: list of dicts, each with 'row_num' plus {column_name: value}.
        Header match ignores case; missing columns are created at the end.
        """
        workbook = load_workbook(file_path)
        sheet = workbook[sheet_name] if sheet_name else workbook.active

        header_cols = {
            str(cell.value).strip().lower(): cell.column
            for cell in sheet[1]
            if cell.value is not None
        }

        for result in results:
            for key, value in result.items():
                if key == "row_num":
                    continue
                if key.lower() not in header_cols:
                    col = sheet.max_column + 1
                    sheet.cell(row=1, column=col, value=key)
                    header_cols[key.lower()] = col
                cell = sheet.cell(row=result["row_num"], column=header_cols[key.lower()], value=value)
                cell.alignment = Alignment(wrap_text=True, vertical="top")

        workbook.save(file_path)

    @staticmethod
    def split_lines(text):
        """Split a cell with one item per line (e.g. retrieved chunks) into a clean list."""
        return [line.strip() for line in text.split("\n") if line.strip()]

    @staticmethod
    def parse_turns(text):
        """Parse a conversation cell into a list of (role, content) tuples.

        One turn per line, starting with 'User:' or 'Assistant:'.
        """
        turns = []
        for line in text.split("\n"):
            line = line.strip()
            if not line:
                continue
            for prefix, role in (("user:", "user"), ("assistant:", "assistant")):
                if line.lower().startswith(prefix):
                    turns.append((role, line[len(prefix):].strip()))
                    break
            else:
                raise ValueError(f"Line must start with 'User:' or 'Assistant:': {line}")
        return turns
