import { renderToString } from "react-dom/server";
import { expect, test } from "vitest";
import Page from "../app/page";

test("page renders the EdgeProof heading inside main", () => {
  expect(renderToString(<Page />)).toBe("<main><h1>EdgeProof</h1></main>");
});
